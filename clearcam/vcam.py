"""Sends frames to the virtual camera driver through shared memory.

Follows the protocol in UnityCapture's shared.inl (MIT). The driver, loaded in
the calling app, creates the memory and raises the "want" event for each frame,
so waiting on that event tells us whether anyone is watching, at no CPU cost.
"""

import ctypes
from ctypes import wintypes

import cv2
import numpy as np

# int32: max_size, width, height, stride, format, resize, mirror, timeout
_HEADER_BYTES = 32
_WAIT_OK = (0, 0x80)  # signalled, or a mutex whose owner died

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)


def _api(name, result, *args):
    function = getattr(_k32, name)
    function.restype, function.argtypes = result, args
    return function


_H, _D, _B, _S = wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.LPCSTR
_open_mutex = _api("OpenMutexA", _H, _D, _B, _S)
_open_event = _api("OpenEventA", _H, _D, _B, _S)
_create_event = _api("CreateEventA", _H, ctypes.c_void_p, _B, _B, _S)
_open_mapping = _api("OpenFileMappingA", _H, _D, _B, _S)
_map_view = _api("MapViewOfFile", ctypes.c_void_p, _H, _D, _D, _D, ctypes.c_size_t)
_unmap_view = _api("UnmapViewOfFile", _B, ctypes.c_void_p)
_wait = _api("WaitForSingleObject", _D, _H, _D)
_set_event = _api("SetEvent", _B, _H)
_release_mutex = _api("ReleaseMutex", _B, _H)
_close = _api("CloseHandle", _B, _H)


class VirtualCamera:
    """Frame sender. Frames are RGBA, uint8, top row first."""

    def __init__(self) -> None:
        self._mutex = self._want = self._sent = self._file = self._view = None

    def connect(self) -> bool:
        """True once an app has opened the camera at least once."""
        if self._view:
            return True
        self._mutex = self._mutex or _open_mutex(0x100000, False, b"UnityCapture_Mutx")
        if not self._mutex:
            return False
        self._want = self._want or _create_event(None, False, False, b"UnityCapture_Want")
        self._sent = self._sent or _open_event(0x0002, False, b"UnityCapture_Sent")
        self._file = self._file or _open_mapping(0x0002, False, b"UnityCapture_Data")
        if not (self._want and self._sent and self._file):
            return False
        self._view = _map_view(self._file, 0x0002, 0, 0, 0)
        return bool(self._view)

    def wait_wanted(self, milliseconds: int) -> bool:
        """Sleep until an app asks for a frame, or the time runs out."""
        return bool(self._want) and _wait(self._want, milliseconds) == 0

    def send(self, frame: np.ndarray) -> None:
        """Publish one frame. The driver only asks for frames after the first."""
        height, width = frame.shape[:2]
        if not self._view or _wait(self._mutex, 100) not in _WAIT_OK:
            return
        try:
            header = (ctypes.c_int32 * 8).from_address(self._view)
            if header[0] < frame.nbytes:
                raise ValueError("frame is larger than the driver's buffer")
            header[1:8] = (width, height, width, 0, 1, 0, 1000)  # stride in pixels; resize on
            pixels = (ctypes.c_uint8 * frame.nbytes).from_address(self._view + _HEADER_BYTES)
            # The driver passes rows on as a Windows bitmap, which starts at the bottom.
            cv2.flip(frame, 0, np.frombuffer(pixels, np.uint8).reshape(frame.shape))
        finally:
            _release_mutex(self._mutex)
        _set_event(self._sent)

    def close(self) -> None:
        if self._view:
            _unmap_view(self._view)
        for handle in (self._mutex, self._want, self._sent, self._file):
            if handle:
                _close(handle)
        self._mutex = self._want = self._sent = self._file = self._view = None
