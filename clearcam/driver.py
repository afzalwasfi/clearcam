"""Adds the ClearCam camera to Windows, or removes it.

Uses the driver's own documented setup (regsvr32), which needs administrator
rights, so Windows shows its permission prompt. The files go to Program Files,
where ordinary programs cannot swap them.
"""

import ctypes
import hashlib
import os
import subprocess
import sys
import winreg
from ctypes import wintypes
from pathlib import Path

CAMERA_NAME = "ClearCam"
INSTALL_FLAG, REMOVE_FLAG = "--install-camera", "--remove-camera"
TARGET = Path(os.environ.get("ProgramW6432", r"C:\Program Files")) / "ClearCam Camera"
_SYSTEM = Path(os.environ.get("SystemRoot", r"C:\Windows"))
_CLSID = "{5C2CD55C-92AD-4999-8666-912BD3E70010}"  # compiled into the 64-bit driver
# File, SHA-256, matching regsvr32
_FILES = (
    ("UnityCaptureFilter64.dll", "72812f5363d8ecb45632253f8c8c888844b1b62e27616f3c8cc21064ccde25e5",
     _SYSTEM / "System32" / "regsvr32.exe"),
    ("UnityCaptureFilter32.dll", "aa3ebdf03dea7f3aab3dd7b724751f49ed71672256b57c6a19aa6809cabf30ba",
     _SYSTEM / "SysWOW64" / "regsvr32.exe"),
)


def is_installed() -> bool:
    """True when Windows knows our copy of the driver."""
    try:
        path = winreg.QueryValue(winreg.HKEY_CLASSES_ROOT, rf"CLSID\{_CLSID}\InprocServer32")
    except OSError:
        return False
    driver = Path(path)
    return driver.parent == TARGET and driver.exists()


def verified_bytes(path: Path, expected: str) -> bytes:
    """Read a driver file, refusing one that is not the build we ship."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path.name} is damaged or was changed")
    return data


def install(source: Path) -> None:
    """Copy and register the driver. Must run as administrator."""
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, digest, regsvr32 in _FILES:
        data = verified_bytes(source / name, digest)
        target = TARGET / name
        if not target.exists() or target.read_bytes() != data:
            target.write_bytes(data)
        subprocess.run([regsvr32, "/s", f"/i:UnityCaptureName={CAMERA_NAME}", target], check=True, timeout=60)


def remove() -> None:
    """Unregister the driver and delete our copy. Must run as administrator."""
    for name, _, regsvr32 in _FILES:
        target = TARGET / name
        if target.exists():
            subprocess.run([regsvr32, "/s", "/u", target], check=True, timeout=60)
            try:
                target.unlink()
            except PermissionError:
                pass  # An open video app still has it loaded; it is already unregistered.
    try:
        TARGET.rmdir()
    except OSError:
        pass


class _ShellExecuteInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD), ("fMask", wintypes.ULONG), ("hwnd", wintypes.HWND),
        ("lpVerb", wintypes.LPCWSTR), ("lpFile", wintypes.LPCWSTR), ("lpParameters", wintypes.LPCWSTR),
        ("lpDirectory", wintypes.LPCWSTR), ("nShow", ctypes.c_int), ("hInstApp", wintypes.HINSTANCE),
        ("lpIDList", ctypes.c_void_p), ("lpClass", wintypes.LPCWSTR), ("hkeyClass", wintypes.HKEY),
        ("dwHotKey", wintypes.DWORD), ("hIcon", wintypes.HANDLE), ("hProcess", wintypes.HANDLE),
    ]


def run_elevated(command: list[str]) -> bool:
    """Ask Windows for permission, run the command, and wait for it to finish."""
    info = _ShellExecuteInfo(cbSize=ctypes.sizeof(_ShellExecuteInfo), fMask=0x40, lpVerb="runas",
                             lpFile=command[0], lpParameters=subprocess.list2cmdline(command[1:]))
    if not ctypes.WinDLL("shell32").ShellExecuteExW(ctypes.byref(info)) or not info.hProcess:
        return False
    kernel = ctypes.WinDLL("kernel32")
    handle, code = wintypes.HANDLE(info.hProcess), wintypes.DWORD(1)
    kernel.WaitForSingleObject(handle, 180_000)
    kernel.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel.CloseHandle(handle)
    return code.value == 0
