"""The background worker: webcam in, finished picture out, only while needed."""

import logging
import threading
import time
from collections.abc import Callable

import cv2
import numpy as np

from .vcam import VirtualCamera

log = logging.getLogger("clearcam")
SIZE = (1280, 720)
IDLE_AFTER = 2.0  # seconds without a request before the webcam is switched off
RETRY_AFTER = 2.0
READY = "Ready: choose ClearCam in Zoom or Meet"
LIVE = "Live"
PREVIEWING = "Preview is open"
BUSY = "Can't reach your webcam. Is another app using it?"

FAILED = "Something went wrong. Details are in clearcam.log"


def open_webcam(index: int) -> cv2.VideoCapture | None:
    """Open the real webcam at 720p, 30 frames a second."""
    # Asking for everything at once sets the webcam up once instead of three times.
    # MJPG matters: uncompressed 720p is often limited to 10 frames a second.
    wanted = [cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"), cv2.CAP_PROP_FRAME_WIDTH, SIZE[0],
              cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1], cv2.CAP_PROP_FPS, 30]
    # Each method fails on some PCs, so try both.
    for method in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        for options in (wanted, []):
            capture = cv2.VideoCapture(index, method, options)
            if capture.isOpened():
                return capture
            capture.release()
    log.warning("Webcam %d could not be opened", index)
    return None


class _Reader(threading.Thread):
    """Reads the webcam beside the picture work, keeping only the newest frame.

    Doing both in turn takes just over a thirtieth of a second on small laptops,
    which would lose every second frame.
    """

    def __init__(self, capture) -> None:
        super().__init__(name="webcam", daemon=True)
        self._capture = capture
        self._ready = threading.Condition()
        self._frame = None
        self._ending = False
        self.failed = False
        self.start()

    def run(self) -> None:
        misses = 0
        while not self._ending and misses < 15:
            ok, frame = self._capture.read()
            if ok:
                misses = 0
                with self._ready:
                    self._frame = frame
                    self._ready.notify()
            else:
                misses += 1
                time.sleep(0.03)
        self.failed = not self._ending

    def next(self) -> np.ndarray | None:
        """The newest unseen frame, or None if none comes soon."""
        with self._ready:
            self._ready.wait_for(lambda: self._frame is not None, 0.1)
            frame, self._frame = self._frame, None
            return frame

    def close(self) -> None:
        self._ending = True
        self.join(3)


class CameraWorker(threading.Thread):
    """Sleeps until an app or the preview wants frames, then runs the webcam."""

    def __init__(self, engine_factory: Callable, placeholder: np.ndarray, index: int = 0,
                 opener: Callable = open_webcam, output: VirtualCamera | None = None) -> None:
        super().__init__(name="camera", daemon=True)
        self.placeholder = placeholder  # RGBA, shown while the webcam starts
        self.index = index
        self.status = READY
        self.latest: np.ndarray | None = None
        self.on_status_change: Callable[[], None] = lambda: None
        self._preview = threading.Event()
        self._stop_event = threading.Event()
        self._engine_factory = engine_factory
        self._opener = opener
        self._output = output or VirtualCamera()
        self._last_wanted = 0.0

    def set_preview(self, on: bool) -> None:
        self._preview.set() if on else self._preview.clear()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        connected = False
        try:
            while not self._stop_event.is_set():
                if not connected and self._output.connect():
                    connected = True
                    # The driver only starts asking once it has seen a first frame.
                    self._output.send(self.placeholder)
                if connected:
                    self._output.wait_wanted(250) and self._mark_wanted()
                else:
                    self._stop_event.wait(0.25)
                if self._needed():
                    try:
                        self._session()
                    except Exception:
                        log.exception("Camera session failed")
                        self._set_status(FAILED)
                        self._stop_event.wait(RETRY_AFTER)
        finally:
            self._output.close()

    def _mark_wanted(self) -> None:
        self._last_wanted = time.monotonic()

    def _needed(self) -> bool:
        if self._stop_event.is_set():
            return False
        return self._preview.is_set() or time.monotonic() - self._last_wanted < IDLE_AFTER

    def _set_status(self, status: str) -> None:
        if status != self.status:
            self.status = status
            self.on_status_change()

    def _poll_output(self) -> None:
        if self._output.connect() and self._output.wait_wanted(0):
            self._mark_wanted()

    def _hold(self, seconds: float) -> None:
        """Keep the calling app supplied with a still picture for a while."""
        end = time.monotonic() + seconds
        while self._needed() and time.monotonic() < end:
            self._output.send(self.placeholder)
            self._poll_output()
            self._stop_event.wait(0.1)

    def _session(self) -> None:
        """Run the webcam until nobody needs it."""
        self._output.send(self.placeholder)
        engine = self._engine_factory()
        while self._needed():
            index = self.index
            capture = self._opener(index)
            if capture is None:
                self._set_status(BUSY)
                self._hold(RETRY_AFTER)
                continue
            try:
                engine.reset()
                self._stream(capture, engine, index)
            finally:
                capture.release()
        self.latest = None
        # Do not leave the last webcam frame for the next app to show.
        self._output.send(self.placeholder)
        self._set_status(READY)

    def _stream(self, capture, engine, index: int) -> None:
        # Opening the webcam can outlast IDLE_AFTER, so allow time to ask again.
        self._mark_wanted()
        reader = _Reader(capture)
        try:
            while self._needed() and index == self.index and not reader.failed:
                frame = reader.next()
                self._poll_output()
                if frame is None:
                    continue
                picture = engine.process(frame)
                self._output.send(picture)
                if self._preview.is_set():
                    self.latest = picture.copy()
                live = time.monotonic() - self._last_wanted < IDLE_AFTER
                self._set_status(LIVE if live else PREVIEWING)
        finally:
            reader.close()
        if reader.failed:
            self._set_status(BUSY)
            self._hold(RETRY_AFTER)
