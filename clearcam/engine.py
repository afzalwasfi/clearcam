"""Turns raw webcam frames into clean, bright, sharp ones with a new background.

Anything clever (motion, exposure, the person mask) is worked out on small copies
of the frame. Full-size work uses 8-bit OpenCV operations on short strips that fit
in the processor's cache, which is several times faster than whole-frame passes.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(2)

_MODEL_SIZE = (256, 144)
_NEW_SHARE = 0.25  # share of the new frame where nothing moves; lower would leave ghosts
_STRIP = 48  # rows handled at a time; must be even
_PAD = 2  # extra pixels around a strip, needed by the sharpening blur
_STILL_MASK_EVERY = 3  # frames between looks for the person while nothing moves
_BUSY_MS = 27.0  # slower than this and the person is looked for in every second frame
_TONE_EVERY = 3  # exposure changes slowly, so it needs measuring only now and then
_OFF_MASK_EVERY = 15  # in "off" mode the mask only guides exposure, so it can be old


def _cover(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Centre-crop to the shape of size, then resize. May return the input itself."""
    width, height = size
    h, w = image.shape[:2]
    if (w, h) == size:
        return image
    crop_w = max(1, min(w, round(h * width / height)))
    crop_h = max(1, min(h, round(w * height / width)))
    x, y = (w - crop_w) // 2, (h - crop_h) // 2
    image = image[y:y + crop_h, x:x + crop_w]
    if (crop_w, crop_h) == size:
        return image
    shrink = crop_w >= 2 * width
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)


def _ramp(x, low, high):
    """0 at or below low, 1 at or above high, straight in between."""
    return float(np.clip((x - low) / (high - low), 0, 1))


def _enlarge(half: np.ndarray, rows: slice, cols: slice, out: np.ndarray) -> np.ndarray:
    """One part of a half-size map at twice the size, with no seams between parts."""
    top, left = max(0, rows.start // 2 - 1), max(0, cols.start // 2 - 1)
    part = half[top:rows.stop // 2 + 1, left:cols.stop // 2 + 1]
    height, width = part.shape[0] * 2, part.shape[1] * 2
    big = cv2.resize(part, (width, height), out[:height, :width])
    y, x = rows.start - 2 * top, cols.start - 2 * left
    return big[y:y + rows.stop - rows.start, x:x + cols.stop - cols.start]


class _Strips:
    """Runs a function over strips of the frame on two threads."""

    def __init__(self, height: int) -> None:
        self._rows = [slice(y, min(y + _STRIP, height)) for y in range(0, height, _STRIP)]
        self._helper = ThreadPoolExecutor(1, "engine")

    def run(self, work) -> None:
        """Call work(rows, worker) for every strip; worker is 0 or 1."""
        def share(worker):
            for rows in self._rows[worker::2]:
                work(rows, worker)

        other = self._helper.submit(share, 1)
        try:
            share(0)
        finally:
            other.result()


class _Denoiser:
    """Averages still areas over time and shows moving areas as they are."""

    def __init__(self, size: tuple[int, int], strips: _Strips) -> None:
        self.size, self.half = size, (size[0] // 2, size[1] // 2)
        self._strips = strips
        self._buffers = [np.empty((size[1], size[0], 3), np.uint8) for _ in range(2)]
        self._halves = [np.empty((self.half[1], self.half[0], 3), np.uint8) for _ in range(2)]
        self._weights = np.empty((2, 2, _STRIP + 4, size[0] + 4), np.float32)
        self.clear()

    def clear(self) -> None:
        self._last = self._last_half = None
        self.noise = 1.0

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the cleaned frame and its half-size copy."""
        out, half = self._buffers[0], self._halves[0]
        cv2.resize(frame, self.half, half, interpolation=cv2.INTER_AREA)
        if self._last is None:
            np.copyto(out, frame)
        else:
            share = self._new_share(half)
            every = slice(0, self.size[0])

            def blend(rows, worker):
                new, old = self._weights[worker]
                new = _enlarge(share, rows, every, new)
                old = cv2.subtract(1.0, new, old[:new.shape[0], :new.shape[1]])
                cv2.blendLinear(frame[rows], self._last[rows], new, old, out[rows])

            self._strips.run(blend)
            cv2.resize(out, self.half, half, interpolation=cv2.INTER_AREA)
        self._buffers.reverse()
        self._halves.reverse()
        self._last, self._last_half = out, half
        return out, half

    def _new_share(self, half: np.ndarray) -> np.ndarray:
        """How much of the new frame to use, per pixel: all of it where things move."""
        change = cv2.cvtColor(cv2.absdiff(half, self._last_half), cv2.COLOR_BGR2GRAY)
        change = cv2.blur(cv2.convertScaleAbs(change, None, 8), (5, 5))  # eighths of a step
        # The typical change in a mostly still picture is the noise itself.
        level = min(float(np.median(change[::6, ::6])) / 8, 4.0)
        self.noise += 0.1 * (level - self.noise)
        still = 1.0 + 1.6 * min(level, self.noise + 1)
        table = (np.arange(256, dtype=np.float32) / 8 - still) / (2 + level)
        table = _NEW_SHARE + (1 - _NEW_SHARE) * np.clip(table, 0, 1)
        change = cv2.blur(cv2.dilate(change, np.ones((7, 7), np.uint8)), (7, 7))
        return cv2.LUT(change, table.astype(np.float32))


class _Tone:
    """Chooses exposure, colour balance and contrast, and changes them slowly."""

    _NEUTRAL = np.array([1, 0, 0, 1, 1, 1], np.float64)  # lift, black, contrast, B, G, R
    _DEADBAND = np.array([0.04, 0.006, 0.03, 0.012, 0.012, 0.012])

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self._now, self._goal = self._NEUTRAL.copy(), self._NEUTRAL.copy()
        self._frames = 0
        self._build()

    @property
    def lift(self) -> float:
        return float(self._now[0])

    def update(self, small: np.ndarray, mask: np.ndarray) -> None:
        """Move towards the best settings for this frame (before correction)."""
        goal = self._measure(small, mask)
        if self._frames < 5 or np.any(np.abs(goal - self._goal) > self._DEADBAND):
            self._goal = goal
        speed = 1.0 if self._frames == 0 else 0.4 if self._frames < 5 else 0.08
        self._frames += 1
        step = self._goal - self._now
        if np.any(np.abs(step) > 0.002):
            self._now += speed * step
            self._build()

    def _measure(self, small: np.ndarray, mask: np.ndarray) -> np.ndarray:
        pixels = small[::4, ::4].reshape(-1, 3).astype(np.float32)
        person = mask[::4, ::4].ravel()
        luma = pixels @ np.array([0.114, 0.587, 0.299], np.float32)
        order = np.argsort(luma)
        ranked = luma[order]

        def level(weights, share):
            total = np.cumsum(weights[order])
            return float(ranked[min(np.searchsorted(total, share * total[-1]), len(ranked) - 1)])

        # Bright parts of the person are mostly skin; hair and dark clothes are ignored.
        everything = np.ones_like(person)
        skin = level(person + 0.02, 0.8) / 255
        low, high = level(everything, 0.02) / 255, level(everything, 0.97) / 255

        black = min(0.6 * float(np.clip(low - 0.05, 0, 0.12)), 0.15 * skin)
        target = float(np.clip(skin, 0.62, 0.84))
        skin = float(np.clip((skin - black) / (1 - black), 0.04, 0.96))
        lift = float(np.clip(np.log(1 - target) / np.log(1 - skin), 0.8, 2.8))
        contrast = 0.3 * (1 - _ramp((high - low) * lift, 0.45, 0.75))

        # Colour balance from near-grey surroundings: skin must stay warm.
        brightest, darkest = pixels.max(axis=1), pixels.min(axis=1)
        grey = (brightest < 245) & (luma > 25) & (brightest - darkest < 0.4 * brightest)
        weights = grey * (1 - 0.95 * person)
        trust = _ramp(weights.sum() / len(weights), 0.05, 0.25)
        gains = np.ones(3)
        if trust > 0:
            mean = np.maximum(weights @ pixels / weights.sum(), 1)
            cast = np.log(mean / mean.mean())
            size = np.abs(cast).max()
            correct = 0.75 * trust * _ramp(size, 0.03, 0.10)
            gains = np.clip(np.exp(-correct * cast), 0.8, 1.25)
            gains /= gains @ np.array([0.114, 0.587, 0.299])
        return np.array([lift, black, contrast, *gains])

    def _build(self) -> None:
        lift, black, contrast = self._now[:3]
        x = np.arange(256)[:, None] / 255 * self._now[3:]
        x = np.clip((x - black) / (1 - black), 0, 1)
        x = 1 - (1 - x) ** lift  # brightens like exposure, with a soft highlight end
        x += contrast * (x * x * (3 - 2 * x) - x)
        self.table = np.rint(x * 255).astype(np.uint8)[None]


class _Sharpener:
    """Lifts real detail, and flattens detail too faint to be told from noise."""

    def __init__(self, width: int) -> None:
        self._work = np.empty((5, (_STRIP + 2 * _PAD) * (width + 2 * _PAD) * 3), np.uint8)

    def __call__(self, image: np.ndarray, noise: float) -> None:
        """Sharpen a strip in place. Noise is in brightness steps."""
        soft, up, down, part, limit = (
            buffer[:image.size].reshape(image.shape) for buffer in self._work)
        faint = int(np.clip(round(noise), 1, 8))
        strength = 0.9 - 0.4 * _ramp(noise, 2, 6)
        cv2.GaussianBlur(image, (5, 5), 1.3, soft)
        cv2.subtract(image, soft, up)
        cv2.subtract(soft, image, down)
        for detail, add, remove in ((up, cv2.add, cv2.subtract),
                                    (down, cv2.subtract, cv2.add)):
            limit.fill(faint)
            if faint > 1:
                cv2.min(detail, limit, part)
                remove(image, part, image)
            cv2.subtract(detail, limit, detail)
            limit.fill(16)  # a cap keeps bright outlines off strong edges
            cv2.min(detail, limit, detail)
            cv2.convertScaleAbs(detail, detail, strength)
            add(image, detail, image)


class _Masker:
    """Finds the person, steadies the mask over time and fits it to real edges."""

    def __init__(self, model_path: str | Path, size: tuple[int, int]) -> None:
        self._net = cv2.dnn.readNetFromONNX(str(model_path))
        self._half = (size[0] // 2, size[1] // 2)
        self._quarter = (size[0] // 4, size[1] // 4)
        self._maps = np.empty((5, self._half[1], self._half[0]), np.float32)
        self.clear()

    def clear(self) -> None:
        self._last = None

    def _segment(self, small: np.ndarray) -> np.ndarray:
        """Raw model output: 144x256 floats, 1 = person."""
        self._net.setInput(cv2.dnn.blobFromImage(small, 1 / 255, _MODEL_SIZE, swapRB=True))
        return self._net.forward()[0, 0].copy()

    def find(self, small: np.ndarray) -> np.ndarray:
        """Quarter-size mask. Small wobbles are eased, real movement is followed."""
        mask = self._segment(small)
        if self._last is not None:
            follow = np.clip(cv2.absdiff(mask, self._last) * 2.5 + 0.3, 0, 1)
            mask = self._last + follow * (mask - self._last)
        self._last = mask
        return cv2.resize(self._tidy(mask), self._quarter)

    @staticmethod
    def _tidy(mask: np.ndarray) -> np.ndarray:
        """Fill pinholes in the person and drop small specks elsewhere."""
        solid = (mask > 0.5).astype(np.uint8)
        outlines, tree = cv2.findContours(solid, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if len(outlines) < 2:
            return mask
        mask = mask.copy()
        for index, outline in enumerate(outlines):
            is_hole = tree[0][index][3] >= 0
            if cv2.contourArea(outline) < (120 if is_hole else 250):
                patch = np.zeros_like(solid)
                cv2.drawContours(patch, outlines, index, 1, cv2.FILLED)
                patch = cv2.dilate(patch, None, iterations=2).astype(bool)
                mask[patch] = np.maximum(mask[patch], 0.98) if is_hole else 0
        return mask

    def refine(self, mask: np.ndarray, half: np.ndarray, small: np.ndarray) -> np.ndarray:
        """Half-size mask whose edge follows the picture (a fast guided filter)."""
        box = (9, 9)
        guide = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        mean_g, mean_m = cv2.blur(guide, box), cv2.blur(mask, box)
        cover = cv2.blur(guide * mask, box) - mean_g * mean_m
        spread = cv2.blur(guide * guide, box) - mean_g * mean_g
        a = cover / (spread + 4e-4)
        b = mean_m - a * mean_g
        fine, slope, base, low, high = self._maps
        cv2.resize(cv2.blur(a, box), self._half, slope)
        cv2.resize(cv2.blur(b, box), self._half, base)
        cv2.multiply(cv2.cvtColor(half, cv2.COLOR_BGR2GRAY), slope, fine, 1 / 255, cv2.CV_32F)
        cv2.add(fine, base, fine)
        # Trust the picture only near the model's edge.
        near = np.ones((7, 7), np.uint8)
        cv2.resize(cv2.erode(mask, near), self._half, low)
        cv2.resize(cv2.dilate(mask, near), self._half, high)
        cv2.min(cv2.max(fine, low, fine), high, fine)
        # Tighten, so that the wall behind the person does not show as a rim.
        cv2.addWeighted(fine, 1 / 0.57, fine, 0, -0.33 / 0.57, fine)
        return np.clip(fine, 0, 1, out=fine)


class Engine:
    """Processes one webcam frame at a time; settings may change from any thread."""

    def __init__(self, model_path: str | Path, size: tuple[int, int] = (1280, 720)) -> None:
        self.size = size
        self.mode = "image"  # "image", "blur" or "off"
        self.enhance = True
        self._background = None
        self._reset_wanted = False
        self._quarter = (size[0] // 4, size[1] // 4)
        self._strips = _Strips(size[1])
        self._denoise = _Denoiser(size, self._strips)
        self._tone = _Tone()
        self._sharpen = [_Sharpener(size[0]) for _ in range(2)]
        self._masker = _Masker(model_path, size)
        self._scene = np.empty((size[1], size[0], 4), np.uint8)
        self._half = np.empty((size[1] // 2, size[0] // 2, 3), np.uint8)
        self._outputs = [np.empty((size[1], size[0], 4), np.uint8) for _ in range(3)]
        # Scratch space for each of the two workers.
        padded = (_STRIP + 2 * _PAD) * (size[0] + 2 * _PAD)
        self._toned = np.empty((2, padded * 3), np.uint8)
        self._person = np.empty((2, padded * 4), np.uint8)
        self._weights = np.empty((2, 2, _STRIP + 4, size[0] + 4), np.float32)
        self._pace = 0.0  # recent milliseconds per frame
        self._clear()

    def set_background(self, image: np.ndarray | None) -> None:
        """Use this BGR picture, any size. None makes "image" mode blur instead."""
        if image is not None:
            image = cv2.cvtColor(_cover(image, self.size), cv2.COLOR_BGR2RGBA)
        self._background = image

    def reset(self) -> None:
        """Forget earlier frames; takes effect on the next one."""
        self._reset_wanted = True

    def _clear(self) -> None:
        self._denoise.clear()
        self._tone.clear()
        self._masker.clear()
        self._mask, self._mask_age, self._seen = None, 0, None
        self._count = 0

    def _moved(self, small: np.ndarray) -> bool:
        """Has anything moved since the mask was last worked out?"""
        view = cv2.cvtColor(cv2.resize(small, (80, 45), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self._seen is not None and cv2.countNonZero(cv2.compare(
                cv2.absdiff(view, self._seen), 6, cv2.CMP_GT)) < 4:
            return False
        self._seen = view
        return True

    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return the finished RGBA frame. It is overwritten three calls later."""
        started = time.perf_counter()
        try:
            return self._process(frame_bgr)
        finally:
            self._pace += 0.05 * ((time.perf_counter() - started) * 1000 - self._pace)

    def _process(self, frame_bgr: np.ndarray) -> np.ndarray:
        mode, enhance, background = self.mode, self.enhance, self._background
        if self._reset_wanted:
            self._reset_wanted = False
            self._clear()
        frame = _cover(frame_bgr, self.size)
        out = self._outputs[0]
        self._outputs.append(self._outputs.pop(0))

        if mode == "off" and not enhance:
            self._denoise.clear()
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA, out)

        if enhance:
            frame, half = self._denoise(frame)
        else:
            self._denoise.clear()
            half = cv2.resize(frame, self._denoise.half, self._half, interpolation=cv2.INTER_AREA)
        small = cv2.resize(half, self._quarter, interpolation=cv2.INTER_AREA)

        self._mask_age += 1
        if mode == "off":
            due = self._mask_age >= _OFF_MASK_EVERY
        else:
            rest = self._pace > _BUSY_MS and self._mask_age < 2
            due = not rest and (self._moved(small) or self._mask_age >= _STILL_MASK_EVERY)
        if due or self._mask is None:
            bright = cv2.LUT(small, self._tone.table) if enhance else small
            self._mask, self._mask_age = self._masker.find(bright), 0

        noise = 0.0
        if enhance:
            if self._count < 10 or self._count % _TONE_EVERY == 0:
                self._tone.update(small, self._mask)
            self._count += 1
            noise = self._denoise.noise * self._tone.lift
        if mode == "off":
            self._finish(frame, slice(0, self.size[0]), noise, None, None, out)
            return out

        if enhance:
            small = cv2.LUT(small, self._tone.table)
            half = cv2.LUT(half, self._tone.table, self._half)
        alpha = self._masker.refine(self._mask, half, small)
        if mode == "blur" or background is None:
            background = self._blurred(small)
        np.copyto(out, background)
        columns = np.flatnonzero(alpha.max(axis=0) > 0)
        if len(columns):
            # Nothing outside the person's columns needs any more work.
            cols = slice(max(0, 2 * int(columns[0]) - 2),
                         min(self.size[0], 2 * int(columns[-1]) + 4))
            self._finish(frame, cols, noise, alpha, background, out)
        return out

    def _finish(self, frame, cols, noise, alpha, background, out) -> None:
        """Correct, sharpen and place the camera picture, strip by strip."""
        enhance, table = noise > 0, self._tone.table
        height, width = frame.shape[:2]

        def strip(rows, worker):
            picture = frame[rows, cols]
            if enhance:
                top, left = max(0, rows.start - _PAD), max(0, cols.start - _PAD)
                source = frame[top:min(height, rows.stop + _PAD), left:min(width, cols.stop + _PAD)]
                toned = self._toned[worker][:source.size].reshape(source.shape)
                cv2.LUT(source, table, toned)
                self._sharpen[worker](toned, noise)
                y, x = rows.start - top, cols.start - left
                picture = toned[y:y + picture.shape[0], x:x + picture.shape[1]]
            target = out[rows, cols]
            if alpha is None:
                cv2.cvtColor(picture, cv2.COLOR_BGR2RGBA, target)
                return
            person = self._person[worker][:target.size].reshape(target.shape)
            cv2.cvtColor(picture, cv2.COLOR_BGR2RGBA, person)
            near, far = self._weights[worker]
            near = _enlarge(alpha, rows, cols, near)
            far = cv2.subtract(1.0, near, far[:near.shape[0], :near.shape[1]])
            cv2.blendLinear(person, background[rows, cols], near, far, target)

        self._strips.run(strip)

    def _blurred(self, small: np.ndarray) -> np.ndarray:
        """Blurred room, built only from pixels that are not the person."""
        tiny_size = (self._quarter[0] // 2, self._quarter[1] // 2)
        tiny = cv2.resize(small, tiny_size, interpolation=cv2.INTER_AREA).astype(np.float32)
        room = cv2.dilate(cv2.resize(self._mask, tiny_size), None, iterations=2)
        room = np.clip(1 - 1.5 * room, 0.002, 1)
        total = cv2.GaussianBlur(room, (0, 0), 3.5)
        tiny = cv2.GaussianBlur(tiny * room[..., None], (0, 0), 3.5) / total[..., None]
        tiny = cv2.cvtColor(np.rint(tiny).astype(np.uint8), cv2.COLOR_BGR2RGBA)
        return cv2.resize(tiny, self.size, self._scene)
