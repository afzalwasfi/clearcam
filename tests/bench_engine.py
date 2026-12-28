"""Time Engine.process per mode: python tests/bench_engine.py [portrait.png]"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clearcam.engine import Engine  # noqa: E402

WARM_UP, FRAMES = 20, 150


def make_frames(picture: np.ndarray, count: int = 12) -> list[np.ndarray]:
    """Dim, noisy, slightly moving copies of the picture."""
    rng = np.random.default_rng(1)
    picture = cv2.resize(picture, (1280, 720))
    frames = []
    for i in range(count):
        move = np.float32([[1, 0, 6 * np.sin(i * 2 * np.pi / count)], [0, 1, 0]])
        moved = cv2.warpAffine(picture, move, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
        noisy = moved * 0.6 + rng.normal(0, 5, moved.shape)
        frames.append(np.clip(noisy, 0, 255).astype(np.uint8))
    return frames


def drawn_person() -> np.ndarray:
    picture = np.full((720, 1280, 3), (170, 180, 175), np.uint8)
    cv2.ellipse(picture, (640, 720), (330, 280), 0, 0, 360, (120, 70, 50), -1)
    cv2.ellipse(picture, (640, 300), (130, 170), 0, 0, 360, (130, 160, 210), -1)
    return picture


def main() -> None:
    picture = cv2.imread(sys.argv[1]) if len(sys.argv) > 1 else drawn_person()
    frames = make_frames(picture)
    engine = Engine(ROOT / "models" / "selfie_landscape.onnx")
    engine.set_background(np.random.default_rng(2).integers(0, 255, (900, 1600, 3), np.uint8))
    print("mode   enhance   mean    p95  (ms)")
    for mode in ("image", "blur", "off"):
        for enhance in (True, False):
            engine.mode, engine.enhance = mode, enhance
            engine.reset()
            times = []
            for i in range(WARM_UP + FRAMES):
                start = time.perf_counter()
                engine.process(frames[i % len(frames)])
                times.append((time.perf_counter() - start) * 1000)
            times = times[WARM_UP:]
            print(f"{mode:6} {enhance!s:7} {np.mean(times):6.1f} {np.percentile(times, 95):6.1f}")


if __name__ == "__main__":
    main()
