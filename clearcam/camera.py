"""The background worker: webcam in, finished picture out, only while needed."""

import logging
import os
import threading
import time
from collections.abc import Callable

# Without this, opening a webcam through Media Foundation can take many seconds.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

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
    # Media Foundation does not list DirectShow cameras, so we never pick our own.
    capture = cv2.VideoCapture(index, cv2.CAP_MSMF)
    if not capture.isOpened():
        capture.release()
        return None
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
    capture.set(cv2.CAP_PROP_FPS, 30)
    return capture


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
        misses = 0
        # Opening the webcam can outlast IDLE_AFTER, so allow time to ask again.
        self._mark_wanted()
        while self._needed() and index == self.index:
            ok, frame = capture.read()
            if not ok:
                misses += 1
                if misses >= 15:
                    self._set_status(BUSY)
                    self._hold(RETRY_AFTER)
                    return
                self._stop_event.wait(0.03)
                continue
            misses = 0
            picture = engine.process(frame)
            self._output.send(picture)
            self._poll_output()
            if self._preview.is_set():
                self.latest = picture.copy()
            live = time.monotonic() - self._last_wanted < IDLE_AFTER
            self._set_status(LIVE if live else PREVIEWING)
