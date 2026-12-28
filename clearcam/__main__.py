"""Starts ClearCam in the notification area."""

import ctypes
import logging
import os
import subprocess
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
FROZEN = getattr(sys, "frozen", False)
WELCOME = (
    "ClearCam needs to add a camera called \"ClearCam\" to Windows. "
    "Windows will ask for your permission.\n\n"
    "Afterwards, choose ClearCam as your camera in Zoom, Google Meet or Teams.\n\nAdd it now?"
)
log = logging.getLogger("clearcam")


def own_command(*arguments: str) -> list[str]:
    """The command that starts this program again."""
    if FROZEN:
        return [sys.executable, *arguments]
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    return [os.fspath(pythonw), os.fspath(ROOT / "run.pyw"), *arguments]


def message(text: str, flags: int) -> int:
    return ctypes.windll.user32.MessageBoxW(None, text, "ClearCam", flags | 0x10000)


class App:
    """Ties the settings, the camera worker and the tray menu together."""

    def __init__(self) -> None:
        from . import backgrounds, config
        from .camera import CameraWorker

        self._backgrounds, self._config_module = backgrounds, config
        self._config_path = config.DATA_DIR / "config.json"
        self.config = config.load(self._config_path)
        self.autostart_command = subprocess.list2cmdline(own_command("--background"))
        self._engine = None
        self._lock = threading.Lock()
        self._loaded: tuple | None = None
        self.worker = CameraWorker(self._make_engine, self._placeholder(), self.config.camera_index)

    @property
    def on_status_change(self):
        return self.worker.on_status_change

    @on_status_change.setter
    def on_status_change(self, callback) -> None:
        self.worker.on_status_change = callback

    def _background(self):
        """The chosen picture; the first built-in one if it has gone missing."""
        path = self._backgrounds.find(self.config.background)
        key = (path, path.stat().st_mtime) if path else None
        if self._loaded is None or self._loaded[0] != key:
            self._loaded = (key, self._backgrounds.load_image(path) if path else None)
        return self._loaded[1]

    def _placeholder(self):
        """A still picture for the moment before the webcam is ready."""
        import cv2
        import numpy as np

        from .camera import SIZE

        image = self._background()
        if image is None:
            return np.full((SIZE[1], SIZE[0], 4), (32, 32, 36, 255), np.uint8)
        return cv2.cvtColor(cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGBA)

    def _configure(self, engine) -> None:
        engine.mode, engine.enhance = self.config.mode, self.config.enhance
        engine.set_background(self._background())

    def _make_engine(self):
        """Load the model on first use, so an idle ClearCam stays small."""
        with self._lock:
            if self._engine is None:
                from .engine import Engine

                self._engine = Engine(ROOT / "models" / "selfie_landscape.onnx")
                self._configure(self._engine)
            return self._engine

    def apply(self) -> None:
        self._config_module.save(self.config, self._config_path)
        with self._lock:
            self.worker.placeholder = self._placeholder()
            self.worker.index = self.config.camera_index
            if self._engine is not None:
                self._configure(self._engine)

    def status(self) -> str:
        return self.worker.status if self.camera_installed() else "Camera not added to Windows yet"

    def camera_installed(self) -> bool:
        from . import driver

        return driver.is_installed()

    def install_camera(self) -> None:
        from . import driver

        driver.run_elevated(own_command(driver.INSTALL_FLAG))
        self.on_status_change()

    def remove_camera(self) -> None:
        from . import driver

        driver.run_elevated(own_command(driver.REMOVE_FLAG))
        self.on_status_change()

    def set_preview(self, on: bool) -> None:
        self.worker.set_preview(on)

    def preview_frame(self):
        return self.worker.latest

    def quit(self) -> None:
        self.worker.stop()
        self.worker.join(3)


def first_run(app: App) -> None:
    """Offer to add the camera, and say how it went."""
    if message(WELCOME, 0x24) != 6:
        return
    app.install_camera()
    if app.camera_installed():
        message("Done. Restart Zoom or your browser, then choose ClearCam as your camera.", 0x40)
    else:
        message("The camera was not added. You can try again from the ClearCam tray menu.", 0x30)


def self_test() -> int:
    """Check that the model, pictures and engine all work, without the webcam."""
    import numpy as np

    from . import backgrounds, driver
    from .engine import Engine

    engine = Engine(ROOT / "models" / "selfie_landscape.onnx")
    pictures = [backgrounds.load_image(path) for _, path in backgrounds.list_builtin()]
    engine.set_background(pictures[0])
    output = engine.process(np.full((720, 1280, 3), 90, np.uint8))
    for name, digest, _ in driver._FILES:
        driver.verified_bytes(ROOT / "driver" / name, digest)
    good = len(pictures) == 6 and all(p is not None for p in pictures) and output.shape == (720, 1280, 4)
    return 0 if good else 1


def run_app(quiet: bool) -> int:
    mutex = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = mutex.CreateMutexW(None, False, "ClearCam.SingleInstance")
    if ctypes.get_last_error() == 183:
        if not quiet:
            message("ClearCam is already running. Look for its icon near the clock.", 0x40)
        return 0
    from . import tray

    app = App()
    app.worker.start()
    if not quiet and not app.camera_installed():
        threading.Thread(target=first_run, args=(app,), daemon=True).start()
    tray.run_tray(app)
    app.quit()
    del handle
    return 0


def main(arguments: list[str]) -> int:
    from . import driver

    if driver.INSTALL_FLAG in arguments:
        driver.install(ROOT / "driver")
        return 0
    if "--start-with-windows" in arguments:  # used by the installer
        from . import config

        config.set_autostart(True, subprocess.list2cmdline(own_command("--background")))
        return 0
    if "--self-test" in arguments:
        return self_test()
    if driver.REMOVE_FLAG in arguments:
        driver.remove()
        return 0
    from .config import DATA_DIR

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(DATA_DIR / "clearcam.log", maxBytes=200_000, backupCount=1, encoding="utf-8")
    logging.basicConfig(level=logging.INFO, handlers=[handler], format="%(asctime)s %(levelname)s %(message)s")
    try:
        return run_app("--background" in arguments)
    except Exception:
        log.exception("ClearCam stopped")
        message("ClearCam ran into a problem and had to close. Details are in clearcam.log.", 0x10)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
