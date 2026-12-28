"""The worker and shared-memory sender, against a stand-in for the driver."""

import ctypes
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from clearcam import camera, driver, vcam


class FakeDriver:
    """Behaves as the driver does inside Zoom: owns the memory, asks for frames."""

    SIZE = 32 + 3840 * 2160 * 8

    def __init__(self):
        k = self.k = ctypes.WinDLL("kernel32")
        for name in ("CreateMutexA", "CreateEventA", "OpenEventA", "CreateFileMappingA", "MapViewOfFile"):
            getattr(k, name).restype = ctypes.c_void_p
        self.mutex = ctypes.c_void_p(k.CreateMutexA(None, False, b"UnityCapture_Mutx"))
        self.sent = ctypes.c_void_p(k.CreateEventA(None, False, False, b"UnityCapture_Sent"))
        self.file = ctypes.c_void_p(k.CreateFileMappingA(ctypes.c_void_p(-1), None, 4, 0, self.SIZE, b"UnityCapture_Data"))
        self.view = k.MapViewOfFile(self.file, 2, 0, 0, ctypes.c_size_t(0))
        self.header = (ctypes.c_int32 * 8).from_address(self.view)
        self.header[0] = self.SIZE - 32
        self.want = None

    def receive(self):
        """One frame, as shared.inl's Receive does it; None when nothing came."""
        if not self.want:
            handle = self.k.OpenEventA(2, False, b"UnityCapture_Want")
            if not handle:
                return None
            self.want = ctypes.c_void_p(handle)
        if not self.header[1]:
            return None
        self.k.SetEvent(self.want)
        if self.k.WaitForSingleObject(self.sent, 200):
            return None
        self.k.WaitForSingleObject(self.mutex, -1)
        width, height = self.header[1], self.header[2]
        pixels = np.ctypeslib.as_array((ctypes.c_uint8 * (width * height * 4)).from_address(self.view + 32))
        frame = pixels.reshape(height, width, 4)[::-1].copy()  # a bottom-up bitmap, as Windows shows it
        self.k.ReleaseMutex(self.mutex)
        return frame

    def close(self):
        self.k.UnmapViewOfFile(ctypes.c_void_p(self.view))
        for handle in (self.mutex, self.sent, self.file, self.want):
            if handle:
                self.k.CloseHandle(handle)


class FakeWebcam:
    opened = released = 0

    def __init__(self, index):
        type(self).opened += 1

    def read(self):
        time.sleep(0.01)
        return True, np.full((720, 1280, 3), 7, np.uint8)

    def release(self):
        type(self).released += 1


class FakeEngine:
    def reset(self):
        pass

    def process(self, frame):
        return np.full((720, 1280, 4), 200, np.uint8)


def wait_for(condition, seconds=6):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


class WorkerTest(unittest.TestCase):
    def setUp(self):
        FakeWebcam.opened = FakeWebcam.released = 0
        self.opener = FakeWebcam
        self.worker = camera.CameraWorker(FakeEngine, np.full((720, 1280, 4), 50, np.uint8),
                                          opener=lambda index: self.opener(index))
        self.worker.start()

    def tearDown(self):
        self.worker.stop()
        self.worker.join(5)

    def test_webcam_runs_only_while_an_app_watches_and_can_be_reopened(self):
        time.sleep(0.6)
        self.assertEqual(FakeWebcam.opened, 0)
        app = FakeDriver()
        self.addCleanup(app.close)
        for session in (1, 2):
            values = set()

            def live():
                frame = app.receive()
                if frame is not None:
                    values.add(int(frame[0, 0, 0]))
                return 200 in values

            self.assertTrue(wait_for(live))
            self.assertEqual(FakeWebcam.opened, session)
            self.assertEqual(self.worker.status, camera.LIVE)
            self.assertTrue(wait_for(lambda: FakeWebcam.released == session), "webcam stayed on")
            self.assertTrue(wait_for(lambda: self.worker.status == camera.READY))

    def test_preview_turns_the_webcam_on_and_off(self):
        self.worker.set_preview(True)
        self.assertTrue(wait_for(lambda: self.worker.latest is not None))
        self.worker.set_preview(False)
        self.assertTrue(wait_for(lambda: FakeWebcam.released == 1 and self.worker.latest is None))

    def test_busy_webcam_is_reported_and_retried(self):
        self.opener = lambda index: None
        self.worker.set_preview(True)
        self.assertTrue(wait_for(lambda: self.worker.status == camera.BUSY))
        self.opener = FakeWebcam
        self.assertTrue(wait_for(lambda: self.worker.status == camera.PREVIEWING or self.worker.status == camera.LIVE))


class SenderTest(unittest.TestCase):
    def test_picture_arrives_the_right_way_up_with_the_right_colours(self):
        app = FakeDriver()
        self.addCleanup(app.close)
        sender = vcam.VirtualCamera()
        self.addCleanup(sender.close)
        self.assertTrue(sender.connect())
        picture = np.random.default_rng(1).integers(0, 255, (720, 1280, 4), np.uint8)
        sender.send(picture)
        np.testing.assert_array_equal(app.receive(), picture)


class DriverFilesTest(unittest.TestCase):
    folder = Path(__file__).parents[1] / "driver"

    def test_shipped_files_match_their_fingerprints(self):
        for name, digest, _ in driver._FILES:
            driver.verified_bytes(self.folder / name, digest)

    def test_changed_file_is_refused(self):
        with self.assertRaises(ValueError):
            driver.verified_bytes(self.folder / driver._FILES[0][0], "0" * 64)


if __name__ == "__main__":
    unittest.main()
