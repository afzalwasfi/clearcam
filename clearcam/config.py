"""The user's settings, and starting with Windows."""

import json
import os
import tempfile
import winreg
from dataclasses import asdict, dataclass
from pathlib import Path

DATA_DIR = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "ClearCam"
DEFAULT_BACKGROUND = "01-bright-office.jpg"
MODES = ("image", "blur", "off")

_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
_RUN_NAME = "ClearCam"


def _is_file_name(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and not set(value) & set('/\\:\0')


# What each setting must look like to be accepted from the file.
_VALID = {
    "background": _is_file_name,
    "mode": lambda value: isinstance(value, str) and value in MODES,
    "enhance": lambda value: isinstance(value, bool),
    "camera_index": lambda value: type(value) is int and 0 <= value < 100,
}


@dataclass
class Config:
    """The settings. `background` is a file name, unique across all backgrounds."""

    background: str = DEFAULT_BACKGROUND
    mode: str = "image"
    enhance: bool = True
    camera_index: int = 0

    def save(self, path) -> None:
        """Write the settings so that a crash never leaves half a file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                json.dump(asdict(self), file, indent=2)
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise


def load(path) -> Config:
    """Read the settings. Anything missing or wrong keeps its default."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return Config()
    if not isinstance(data, dict):
        return Config()
    return Config(**{key: data[key] for key, valid in _VALID.items()
                     if key in data and valid(data[key])})


def save(config: Config, path) -> None:
    """Same as config.save(path)."""
    config.save(path)


def is_autostart() -> bool:
    """True when Windows starts ClearCam at sign-in."""
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY) as key:
            return bool(winreg.QueryValueEx(key, _RUN_NAME)[0])
    except OSError:
        return False


def set_autostart(on: bool, command: str) -> None:
    """Start ClearCam at sign-in with this command line, or stop doing so."""
    if on:
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, _RUN_NAME, 0, winreg.REG_SZ, command)
        return
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, _RUN_NAME)
    except FileNotFoundError:
        pass
