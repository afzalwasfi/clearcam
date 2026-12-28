"""The built-in and custom background pictures."""

import io
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import config

SIZE = (1920, 1080)
EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")


def assets_dir() -> Path:
    """Where the icon and built-in backgrounds are, also when packaged."""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent)) / "assets"


def custom_dir() -> Path:
    return config.DATA_DIR / "backgrounds"


def _pictures(folder: Path) -> list[Path]:
    try:
        files = [p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS and p.is_file()]
    except OSError:
        return []
    return sorted(files, key=lambda p: p.name.lower())


def list_builtin() -> list[tuple[str, Path]]:
    """Built-in backgrounds. "02-warm-wall.jpg" is shown as "Warm wall"."""
    return [(re.sub(r"^\d+-", "", p.stem).replace("-", " ").capitalize(), p)
            for p in _pictures(assets_dir() / "backgrounds")]


def list_custom() -> list[tuple[str, Path]]:
    """Backgrounds the user added."""
    return [(p.stem, p) for p in _pictures(custom_dir())]


def list_backgrounds() -> list[tuple[str, Path]]:
    """All backgrounds as (label, path): built-in first, then custom."""
    return list_builtin() + list_custom()


def find(name: str) -> Path | None:
    """The picture with this file name, or the default one if it is gone."""
    paths = [path for _, path in list_backgrounds()]
    return next((p for p in paths if p.name.lower() == name.lower()), paths[0] if paths else None)


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode.startswith("I;16"):
        return Image.fromarray((np.asarray(image) >> 8).astype(np.uint8)).convert("RGB")
    if image.has_transparency_data:
        image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        return Image.alpha_composite(white, image).convert("RGB")
    return image.convert("RGB")


def add_custom(path) -> Path:
    """Copy a picture into the custom folder and return the copy.

    Raises ValueError, with a message fit for the user, if it is not a picture.
    """
    path = Path(path)
    try:
        with Image.open(path) as image:
            image = _to_rgb(ImageOps.exif_transpose(image))
    except FileNotFoundError:
        raise ValueError(f"{path.name} could not be found.") from None
    except Exception as error:  # Pillow raises many kinds for damaged files
        raise ValueError(f"{path.name} is not a picture ClearCam can open. "
                         "Try a JPEG or PNG.") from error

    scale = max(SIZE[0] / image.width, SIZE[1] / image.height)
    if scale < 1:
        size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(size, Image.Resampling.LANCZOS)
    data = io.BytesIO()
    try:
        image.save(data, "JPEG", quality=92)
    except (OSError, ValueError) as error:  # JPEG allows 65,535 pixels a side
        raise ValueError(f"{path.name} is too long or too wide to use.") from error

    folder = custom_dir()
    folder.mkdir(parents=True, exist_ok=True)
    taken = {p.name.lower() for _, p in list_backgrounds()}
    stem = path.stem[:80].strip(" .") or "background"
    number = 1
    while True:
        target = folder / (f"{stem}.jpg" if number == 1 else f"{stem} ({number}).jpg")
        number += 1
        if target.name.lower() in taken:
            continue
        try:
            file = open(target, "xb")
        except FileExistsError:
            continue
        try:
            with file:
                file.write(data.getbuffer())
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        return target


def remove_custom(path) -> None:
    """Delete a custom background. Refuses any file outside the custom folder."""
    path = Path(path).resolve()
    if path.parent != custom_dir().resolve() or path.suffix.lower() not in EXTENSIONS:
        raise ValueError("Only backgrounds you added can be removed.")
    path.unlink(missing_ok=True)


def load_image(path) -> np.ndarray | None:
    """Read a picture as BGR uint8, or None if that fails. Any file name works."""
    try:
        return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except (OSError, ValueError, cv2.error):
        return None
