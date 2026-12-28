"""Engine tests on made-up pictures: python -m unittest tests.test_engine"""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clearcam.engine import Engine  # noqa: E402

MODEL = ROOT / "models" / "selfie_landscape.onnx"


def scene(gain: float = 1.0) -> np.ndarray:
    """A grey room with a skin-coloured oval in the middle."""
    picture = np.full((720, 1280, 3), (150, 152, 150), np.uint8)
    picture[:, ::80] = 90
    cv2.ellipse(picture, (640, 400), (200, 280), 0, 0, 360, (135, 165, 215), -1)
    return np.clip(picture * gain, 0, 255).astype(np.uint8)


def oval_mask(_small: np.ndarray) -> np.ndarray:
    """Stands in for the model, which finds nobody in a drawing."""
    mask = np.zeros((144, 256), np.float32)
    cv2.ellipse(mask, (128, 80), (40, 56), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(mask, (5, 5), 0)


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(MODEL)
        self.engine._masker._segment = oval_mask

    def run_frames(self, frame, count):
        for _ in range(count):
            out = self.engine.process(frame)
        return out.copy()

    def assert_frame(self, out):
        self.assertEqual(out.shape, (720, 1280, 4))
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(out.flags["C_CONTIGUOUS"])
        self.assertTrue((out[..., 3] == 255).all())

    def test_output_format_with_the_real_model(self):
        engine = Engine(MODEL)
        engine.set_background(np.full((300, 500, 3), 80, np.uint8))
        for mode in ("image", "blur", "off"):
            for enhance in (True, False):
                engine.mode, engine.enhance = mode, enhance
                for _ in range(2):
                    self.assert_frame(engine.process(scene()))

    def test_odd_input_sizes(self):
        for width, height in ((640, 480), (641, 359), (1920, 1080), (333, 777), (2, 2)):
            with self.subTest(size=(width, height)):
                self.assert_frame(self.engine.process(cv2.resize(scene(), (width, height))))

    def test_input_is_never_changed(self):
        frame = scene()
        self.run_frames(frame, 3)
        np.testing.assert_array_equal(frame, scene())

    def test_dark_frame_gets_brighter(self):
        self.engine.mode = "off"
        dark = scene(0.3)
        out = self.run_frames(dark, 10)
        self.assertGreater(out[..., :3].mean(), dark.mean() * 1.7)

    def test_good_frame_barely_changes(self):
        self.engine.mode = "off"
        good = scene()
        out = cv2.cvtColor(self.run_frames(good, 10), cv2.COLOR_RGBA2BGR)
        self.assertLess(cv2.absdiff(out, good).mean(), 6)

    def test_still_picture_does_not_flicker(self):
        for mode in ("image", "blur", "off"):
            self.engine.mode = mode
            before = self.run_frames(scene(0.5), 60)
            for _ in range(20):
                after = self.engine.process(scene(0.5)).copy()
                self.assertLessEqual(int(cv2.absdiff(before, after).max()), 1)
                before = after

    def test_noise_is_reduced(self):
        self.engine.mode = "off"
        rng = np.random.default_rng(0)
        clean, frames, inputs = scene().astype(np.float32), [], []
        for i in range(30):
            noisy = np.clip(clean + rng.normal(0, 6, clean.shape), 0, 255).astype(np.uint8)
            out = self.engine.process(noisy)
            if i >= 18:
                inputs.append(noisy[::4, ::4].astype(np.float32))
                frames.append(out[::4, ::4, :3].astype(np.float32))
        self.assertLess(self.engine._tone.lift, 1.2)  # so brightness does not skew the result
        self.assertLess(np.std(frames, axis=0).mean(), 0.6 * np.std(inputs, axis=0).mean())

    def test_moving_object_leaves_no_trail(self):
        self.engine.mode = "off"
        self.engine._tone.update = lambda *_: None
        room = np.full((720, 1280, 3), 120, np.uint8)
        for i in range(20):
            frame = room.copy()
            frame[300:400, 100 + 20 * i:200 + 20 * i] = 220
            out = self.engine.process(frame)
        behind = out[310:390, 300:460, :3].astype(int)  # just left of the object at x=480
        self.assertLessEqual(np.abs(behind - 120).max(), 3)

    def test_new_background_is_unaltered_away_from_the_person(self):
        background = np.random.default_rng(3).integers(0, 256, (720, 1280, 3), np.uint8)
        self.engine.set_background(background)
        out = cv2.cvtColor(self.run_frames(scene(0.4), 5), cv2.COLOR_RGBA2BGR)
        away = cv2.dilate(cv2.resize(oval_mask(None), (1280, 720)), np.ones((61, 61))) == 0
        self.assertGreater(away.mean(), 0.5)
        np.testing.assert_array_equal(out[away], background[away])
        self.assertGreater(cv2.absdiff(out, background)[380:420, 600:680].mean(), 20)

    def test_off_shows_the_real_room(self):
        self.engine.set_background(np.zeros((720, 1280, 3), np.uint8))
        self.engine.mode, self.engine.enhance = "off", False
        out = self.engine.process(scene())
        np.testing.assert_array_equal(cv2.cvtColor(out, cv2.COLOR_RGBA2BGR), scene())

    def test_without_a_picture_the_room_is_blurred(self):
        frame = scene()
        cv2.rectangle(frame, (40, 100), (80, 600), (0, 0, 0), -1)
        without = self.run_frames(frame, 1)
        self.engine.reset()
        self.engine.mode = "blur"
        np.testing.assert_array_equal(without, self.run_frames(frame, 1))
        self.assertGreater(without[300, 60, 0], 40)  # the black bar is smeared out

    def test_person_does_not_bleed_into_the_blur(self):
        self.engine.mode, self.engine.enhance = "blur", False
        frame = np.full((720, 1280, 3), 60, np.uint8)
        cv2.ellipse(frame, (640, 400), (200, 280), 0, 0, 360, (240, 240, 240), -1)
        out = self.run_frames(frame, 3)
        self.assertLess(out[400, 380:410, :3].max(), 75)

    def test_reset_forgets_the_last_picture(self):
        self.engine.mode = "off"
        self.run_frames(scene(), 3)
        self.engine.reset()
        after_reset = self.run_frames(scene(0.5), 1)
        fresh = Engine(MODEL)
        fresh._masker._segment = oval_mask
        fresh.mode = "off"
        np.testing.assert_array_equal(after_reset, fresh.process(scene(0.5)))


if __name__ == "__main__":
    unittest.main()
