"""Draw ClearCam's icon and default backgrounds.

    python tools/make_assets.py            everything (some minutes)
    python tools/make_assets.py icon office quick     only these, as fast drafts

All art is original and made by this code: rooms are modelled from simple
shapes and lit by the small path tracer beside this file.
"""

import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracer import Scene, render  # noqa: E402

ASSETS = Path(__file__).resolve().parent.parent / "assets"
CAMERA = {"eye": (0, 1.25, 0), "target": (0, 1.3, -3), "fov": 70, "focus": 0.95, "aperture": 0.022}


def grain(scale=(3, 60, 3), strength=0.12):
    """A wood-like streak pattern for a material."""
    def texture(p):
        q = p * np.array(scale, np.float32)
        wave = (np.sin(q[:, 0] * 7 + 2 * np.sin(q[:, 1] * 0.31 + q[:, 2]))
                + np.sin(q[:, 1] * 1.7 + 1.5 * np.sin(q[:, 0] * 0.9))
                + np.sin(q[:, 2] * 5 + q[:, 1] * 0.7))
        return (1 + strength * wave / 2)[:, None].astype(np.float32)
    return texture


def mottled(strength=0.05, size=2.2):
    """Slow uneven variation, as on hand-finished plaster."""
    def texture(p):
        q = p * size
        wave = (np.sin(q[:, 0] * 2.1 + 1.7 * np.sin(q[:, 1] * 1.3))
                + np.sin(q[:, 1] * 2.9 + 1.3 * np.sin(q[:, 0] * 2.3 + 1))
                + 0.6 * np.sin(q[:, 0] * 6.1 + q[:, 1] * 4.7))
        return (1 + strength * wave / 2)[:, None].astype(np.float32)
    return texture


def room(s, wall, floor, back=-3.2, left=-3.4, right=3.4, top=2.75, ceiling=None):
    """Back wall, side walls, floor and ceiling; open behind the camera."""
    s.box((left - 1, -0.2, back - 0.2), (right + 1, top + 0.2, back), wall, group="room")
    s.box((right, 0, back), (right + 0.2, top, 2.5), wall, group="room")
    s.box((left - 1, -0.2, back), (right + 1, 0, 2.5), floor, group="room")
    s.box((left - 1, top, back), (right + 1, top + 0.2, 2.5), wall if ceiling is None else ceiling,
          group="room")
    s.box((left - 1, -0.2, 2.5), (right + 1, top + 0.2, 2.7), wall, group="room")


def plant(s, base, height, leaf_colours, pot, rng, leaves=60, spread=0.45, length=0.16, name="plant",
          width=0.42):
    """A bushy potted plant with arching stems."""
    x, y, z = base
    s.cylinder((x, y, z), 0.13 * height, 0.27 * height, pot, 0.17 * height, group=name + "pot")
    greens = [s.material(c, gloss=0.03, rough=0.35) for c in leaf_colours]
    start = np.array([x, y + 0.25 * height, z])
    for i in range(leaves):
        turn = i * 2.39996 + rng.normal(0, 0.25)
        rise = (i + 0.5) / leaves
        out = spread * height * (0.35 + 0.65 * np.sin(np.pi * (0.25 + 0.7 * rise)))
        out *= rng.uniform(0.45, 1.05)
        heading = np.array([np.cos(turn), 0, np.sin(turn)])
        centre = start + heading * out + np.array([0, height * 0.75 * rise ** 0.8, 0])
        along = heading * np.cos(0.4) + np.array([0, rng.uniform(-0.5, 0.75), 0])
        along *= length * height * rng.uniform(0.7, 1.15) / np.linalg.norm(along)
        across = np.cross(along, [0, 1, 0]) + rng.normal(0, 0.25, 3) * np.linalg.norm(along)
        across -= along * (across @ along) / (along @ along)
        across *= np.linalg.norm(along) * width / np.linalg.norm(across)
        s.leaf(centre, along, across, greens[rng.integers(len(greens))], group=name)
    stem = s.material((0.12, 0.09, 0.05))
    for _ in range(4):
        dx, dz = rng.normal(0, 0.03 * height, 2)
        s.cylinder((x + dx, y + 0.2 * height, z + dz), 0.008 * height + 0.004, 0.6 * height, stem,
                   0.004, group=name + "pot")


def books(s, x0, x1, y, z, tall, colours, rng, group, fill=1.0):
    """A row of books standing on a shelf, with small gaps and a few leaning."""
    x = x0
    end = x0 + (x1 - x0) * fill
    while x < end - 0.02:
        wide = rng.uniform(0.016, 0.05)
        high = tall * rng.uniform(0.66, 0.93)
        deep = rng.uniform(0.15, 0.21)
        s.box((x, y, z), (min(x + wide, x1) - 0.0015, y + high, z + deep),
              colours[rng.integers(len(colours))], group=group)
        x += wide + (rng.uniform(0.02, 0.06) if rng.random() < 0.04 else 0)


GREENS = ((0.055, 0.13, 0.045), (0.08, 0.17, 0.06), (0.04, 0.10, 0.045), (0.12, 0.2, 0.07))


def office():
    """A bright, calm office: the default."""
    rng = np.random.default_rng(4)
    s = Scene()
    wall = s.material((0.66, 0.655, 0.63), texture=mottled(0.012))
    white = s.material((0.78, 0.78, 0.76))
    floor = s.material((0.36, 0.25, 0.16), gloss=0.03, rough=0.2, texture=grain((2, 1, 0.6), 0.1))
    oak = s.material((0.47, 0.30, 0.165), gloss=0.03, rough=0.25, texture=grain((0.6, 14, 1), 0.10))
    black = s.material((0.03, 0.03, 0.032), gloss=0.04, rough=0.2)
    blue = s.material((0.10, 0.17, 0.22))
    clay = s.material((0.50, 0.22, 0.13))
    cream = s.material((0.72, 0.66, 0.55))
    s.box((-3.6, -0.2, -3.2), (3.6, 0, 2.5), floor, group="room")
    s.box((-3.6, 2.75, -3.4), (3.6, 2.95, 2.5), white, group="room")
    s.box((3.4, 0, -3.2), (3.6, 2.75, 2.5), wall, group="room")
    s.box((-3.6, 0, 2.5), (3.6, 2.75, 2.7), wall, group="room")
    # The back wall has a tall window at the left
    s.box((-1.42, 0, -3.4), (3.6, 2.75, -3.2), wall, group="room")
    s.box((-3.6, 0, -3.4), (-1.42, 0.52, -3.2), wall, group="room")
    s.box((-3.6, 2.45, -3.4), (-1.42, 2.75, -3.2), wall, group="room")
    for x in (-3.0, -2.22, -1.44):
        s.box((x - 0.03, 0.52, -3.30), (x + 0.03, 2.45, -3.22), white, group="frames")
    for y in (0.545, 2.425):
        s.box((-3.6, y - 0.03, -3.30), (-1.42, y + 0.03, -3.22), white, group="frames")
    s.box((-3.6, 0.49, -3.24), (-1.36, 0.525, -3.08), white, group="frames")

    def outside(d):
        """Pale sky above soft, distant trees."""
        depth = np.maximum(abs(d[:, 2]), 1e-3)
        u, v = d[:, 0] / depth, d[:, 1] / depth
        trees = 0.06 + 0.05 * np.sin(u * 9) + 0.03 * np.sin(u * 23 + 1) + 0.02 * np.sin(u * 51)
        mix = np.clip((v - trees) / 0.05, 0, 1)[:, None]
        clump = (1 + 0.25 * np.sin(u * 37 + 4 * np.sin(v * 21)) * np.sin(v * 33 + u * 8))[:, None]
        green = np.array([0.50, 0.58, 0.44]) * clump
        return (mix * np.array([1.45, 1.6, 1.75]) + (1 - mix) * green).astype(np.float32)
    s.sky = outside
    s.light((-3.4, 0.45, 1.8), (0, 0, -5), (0, 2.05, 0), (4.6, 4.8, 5.1))
    s.light((-1.5, 2.70, -0.5), (0, 0, -1.6), (3, 0, 0), (1.5, 1.35, 1.15))

    # Low oak cabinet with things on it
    s.box((0.80, 0.16, -3.17), (2.80, 0.72, -2.74), oak, group="cabinet")
    s.box((0.78, 0.72, -3.18), (2.82, 0.75, -2.72), oak, group="cabinet")
    for x in (1.47, 2.13):
        s.box((x - 0.004, 0.18, -2.74), (x + 0.004, 0.70, -2.735), black, group="cabinet")
    for x in (0.90, 2.70):
        s.box((x - 0.02, 0, -2.85), (x + 0.02, 0.16, -2.81), black, group="cabinet")
    covers = [s.material(c) for c in ((0.62, 0.58, 0.5), (0.13, 0.2, 0.25), (0.45, 0.2, 0.13),
                                      (0.7, 0.68, 0.62), (0.25, 0.3, 0.25))]
    books(s, 0.93, 1.27, 0.75, -3.08, 0.30, covers, rng, "books")
    s.cylinder((1.84, 0.75, -2.96), 0.07, 0.02, black)
    s.cylinder((1.84, 0.77, -2.96), 0.009, 0.30, black)
    shade = s.material((0.75, 0.66, 0.5), emit=(1.7, 1.25, 0.75))
    s.cylinder((1.84, 1.05, -2.96), 0.15, 0.21, shade, 0.11)
    s.cylinder((1.40, 0.75, -2.94), 0.05, 0.16, clay, 0.035)
    s.ellipsoid((1.55, 0.81, -2.92), (0.065, 0.06, 0.065), cream)

    # Two framed prints
    for x, w in ((0.92, 0.50), (1.54, 0.50)):
        s.box((x, 1.36, -3.2), (x + w, 2.06, -3.17), oak, group="prints")
        s.box((x + 0.025, 1.385, -3.18), (x + w - 0.025, 2.035, -3.167), white, group="prints")
    s.box((1.02, 1.49, -3.17), (1.32, 1.70, -3.164), blue, group="prints")
    s.ellipsoid((1.17, 1.80, -3.166), (0.10, 0.10, 0.006), clay, group="art")
    s.ellipsoid((1.76, 1.62, -3.166), (0.13, 0.17, 0.006), cream, group="art")
    s.ellipsoid((1.81, 1.80, -3.166), (0.09, 0.09, 0.007), blue, group="art")

    # A tall plant by the window
    pot = s.material((0.70, 0.68, 0.64))
    plant(s, (-1.72, 0, -2.72), 1.55, GREENS, pot, rng, leaves=95, spread=0.27, length=0.105)
    return s, CAMERA, {"exposure": 0.80, "warmth": 1.02}


def bookshelf():
    """A full wall of books with warm lamps."""
    rng = np.random.default_rng(11)
    s = Scene()
    wood = s.material((0.23, 0.125, 0.065), gloss=0.03, rough=0.3, texture=grain((1, 12, 1), 0.13))
    back = s.material((0.12, 0.065, 0.036))
    wall = s.material((0.4, 0.34, 0.27))
    floor = s.material((0.2, 0.12, 0.07))
    room(s, wall, floor, back=-2.9)
    tones = ((0.32, 0.07, 0.05), (0.06, 0.11, 0.17), (0.08, 0.15, 0.10), (0.55, 0.45, 0.31),
             (0.40, 0.24, 0.10), (0.62, 0.56, 0.45), (0.14, 0.07, 0.05), (0.10, 0.10, 0.11),
             (0.45, 0.15, 0.07), (0.16, 0.22, 0.24), (0.5, 0.36, 0.18), (0.28, 0.2, 0.15))
    colours = [s.material(np.array(c) * 0.55 + 0.28 * np.mean(c) + 0.01, gloss=0.02, rough=0.4) for c in tones]
    brass = s.material((0.55, 0.36, 0.13), gloss=0.35, rough=0.25)
    pale = s.material((0.62, 0.57, 0.48))
    dark = s.material((0.05, 0.07, 0.08), gloss=0.05, rough=0.3)
    glow = s.material((0.8, 0.6, 0.35), emit=(5.5, 3.3, 1.45))
    s.box((-3, 0, -2.9), (3, 2.75, -2.88), back, group="case")
    edges = np.linspace(-2.45, 2.45, 6)
    levels = (0.10, 0.47, 0.84, 1.21, 1.58, 1.95, 2.32)
    for x in edges:
        s.box((x - 0.016, 0, -2.88), (x + 0.016, 2.72, -2.58), wood, group="case")
    for y in (*levels, 2.70):
        s.box((-2.45, y - 0.014, -2.88), (2.45, y + 0.014, -2.585), wood, group="case")
    gap = levels[1] - levels[0] - 0.028
    special = {(0, 4): "lamp", (4, 3): "lamp", (3, 5): "vase", (1, 5): "stack", (4, 5): "plant",
               (0, 2): "stack", (2, 6): "vase", (1, 3): "half", (3, 3): "half", (0, 6): "half"}
    for column in range(5):
        x0, x1 = edges[column] + 0.02, edges[column + 1] - 0.02
        for row, level in enumerate(levels):
            y, name = level + 0.014, f"b{column}{row // 2}"
            kind = special.get((column, row), "full")
            mid = (x0 + x1) / 2
            if kind == "full":
                books(s, x0, x1, y, -2.86, gap, colours, rng, name, rng.uniform(0.86, 1.0))
            elif kind == "half":
                books(s, x0, x1, y, -2.86, gap, colours, rng, name, 0.55)
                s.ellipsoid((x1 - 0.17, y + 0.075, -2.72), (0.08, 0.075, 0.08), pale)
            elif kind == "stack":
                books(s, x0, x1, y, -2.86, gap, colours, rng, name, 0.5)
                for i in range(4):
                    s.box((x1 - 0.37 + 0.01 * i, y + 0.034 * i, -2.84),
                          (x1 - 0.08 - 0.012 * i, y + 0.034 * i + 0.031, -2.63),
                          colours[rng.integers(len(colours))], rng.normal(0, 0.06), group=name)
                s.cylinder((x1 - 0.22, y + 0.136, -2.73), 0.04, 0.10, brass, 0.05)
            elif kind == "vase":
                s.ellipsoid((mid - 0.12, y + 0.11, -2.72), (0.085, 0.11, 0.085), pale)
                s.cylinder((mid - 0.12, y + 0.19, -2.72), 0.03, 0.07, pale, 0.04)
                s.box((mid + 0.05, y, -2.84), (mid + 0.31, y + 0.25, -2.82), brass, group=name)
                s.box((mid + 0.065, y + 0.015, -2.83), (mid + 0.295, y + 0.235, -2.815), dark, group=name)
            elif kind == "plant":
                plant(s, (mid, y, -2.72), 0.33, GREENS, pale, rng, 34, 0.5, 0.25)
                books(s, x0, x0 + 0.26, y, -2.86, gap, colours, rng, name)
            else:
                s.cylinder((mid, y, -2.73), 0.05, 0.02, brass)
                s.cylinder((mid, y + 0.02, -2.73), 0.008, 0.10, brass)
                s.cylinder((mid, y + 0.11, -2.73), 0.105, 0.15, glow, 0.075)
                s.light((mid + 0.13, y + 0.10, -2.60), (-0.26, 0, 0), (0, 0, -0.24), (5, 3, 1.3))
                books(s, x0, x0 + 0.17, y, -2.86, gap, colours, rng, name)
    s.light((-1.4, 2.6, 0.2), (0, 0, -1.4), (2.8, 0, 0), (4.6, 3.6, 2.5))
    s.light((2.9, 0.6, 0.9), (0, 1.7, 0), (0, 0, -1.6), (1.2, 1.35, 1.6))
    return s, {**CAMERA, "aperture": 0.027}, {"exposure": 1.75, "warmth": 1.0}


def sun_mask():
    """What the sun shines through: window panes, and palm fronds nearer the wall.

    Both are drawn as they fall on the wall, 300 pixels a metre, from x = -3, y = 0.
    """
    scale, size = 300, (1800, 900)
    panes, palm = Image.new("L", size, 0), Image.new("L", size, 255)

    def dot(x, y):
        return ((x + 3) * scale, 900 - y * scale)

    draw = ImageDraw.Draw(panes)
    slope = -0.17
    for i in range(3):
        x0 = -0.95 + i * 0.93
        for low, high in ((0.45, 1.28), (1.36, 2.42)):
            corners = [(x0, low), (x0 + 0.85, low), (x0 + 0.85, high), (x0, high)]
            draw.polygon([dot(x, y + slope * (x - 0.4)) for x, y in corners], fill=255)

    draw = ImageDraw.Draw(palm)
    for x, y, reach, angle, bend in ((1.75, 0.25, 2.0, 1.95, 0.045), (1.8, 0.3, 1.9, 1.62, 0.02),
                                     (1.7, 0.2, 1.65, 2.35, 0.055), (1.85, 0.2, 1.7, 1.35, -0.04)):
        steps = 34
        for i in range(steps):
            nx, ny = x + np.cos(angle) * reach / steps, y + np.sin(angle) * reach / steps
            draw.line([dot(x, y), dot(nx, ny)], fill=0, width=5)
            x, y, angle = nx, ny, angle + bend
            along = i / steps
            if along < 0.22:
                continue
            blade = 0.52 * np.sin(np.pi * (0.10 + 0.84 * (along - 0.22) / 0.78)) ** 0.8
            for side in (-1, 1):
                a = angle + side * (1.0 - 0.45 * along)
                points = []
                for u, w in ((0, 0.004), (0.35, 0.017), (0.7, 0.012), (1, 0), (0.7, -0.012),
                             (0.35, -0.017), (0, -0.004)):
                    droop = -0.10 * u * u * blade
                    points.append(dot(x + np.cos(a) * u * blade - np.sin(a) * w,
                                      y + np.sin(a) * u * blade + np.cos(a) * w + droop))
                draw.polygon(points, fill=0)
    return [np.asarray(m, np.float32) / 255 for m in (panes, palm)]


def warm_wall():
    """Late sun through a window, with a palm's shadow on plaster."""
    s = Scene()
    back = -2.7
    wall = s.material((0.70, 0.55, 0.42), texture=mottled(0.035))
    floor = s.material((0.4, 0.27, 0.17))
    room(s, wall, floor, back=back)
    towards = np.array([-0.75, 0.42, 0.8], np.float32)
    towards /= np.linalg.norm(towards)
    masks = sun_mask()

    def through(x, d):
        flat = x - towards * ((x[:, 2:] - back) / towards[2])  # where this sunbeam meets the wall
        light = np.ones(len(x), np.float32)
        for mask, distance in zip(masks, (2.2, 0.9)):
            p = flat + (d - towards) * distance
            column, row = ((p[:, 0] + 3) * 300).astype(int), (900 - p[:, 1] * 300).astype(int)
            inside = (column >= 0) & (column < 1800) & (row >= 0) & (row < 900)
            light[inside] *= mask[row[inside], column[inside]]
            light[~inside] = 0
        return light
    s.sun = (towards, (2.5, 1.85, 1.2), 0.016, through)
    s.sky = lambda d: np.array([0.62, 0.62, 0.68], np.float32) * np.ones((len(d), 1), np.float32)
    s.light((-3.3, 0.5, 1.8), (0, 0, -3.8), (0, 2.0, 0), (1.5, 1.4, 1.35))
    s.light((-1.2, 2.7, 0.6), (0, 0, -1.6), (2.4, 0, 0), (1.9, 1.6, 1.3))

    # A small shelf at the edge keeps it a real room.
    oak = s.material((0.36, 0.2, 0.10), texture=grain((1, 12, 1), 0.1))
    pale = s.material((0.74, 0.66, 0.55))
    s.box((-2.3, 0.72, -2.69), (-0.92, 0.755, -2.42), oak, group="shelf")
    s.ellipsoid((-1.50, 0.90, -2.55), (0.10, 0.145, 0.10), pale)
    s.cylinder((-1.50, 1.02, -2.55), 0.035, 0.09, pale, 0.045)
    covers = [s.material(c) for c in ((0.6, 0.5, 0.38), (0.35, 0.14, 0.08), (0.2, 0.22, 0.2))]
    for i in range(3):
        s.box((-1.30 + 0.01 * i, 0.755 + 0.03 * i, -2.64), (-1.02 - 0.012 * i, 0.783 + 0.03 * i, -2.46),
              covers[i], 0.03 * i, group="shelf")
    return s, {**CAMERA, "aperture": 0.013}, {"exposure": 0.62, "warmth": 1.0}


def dark_studio():
    """Walnut slats, a warm lamp and a cool glow."""
    rng = np.random.default_rng(21)
    s = Scene()
    wall = s.material((0.055, 0.058, 0.064))
    floor = s.material((0.05, 0.045, 0.04), gloss=0.04, rough=0.2)
    walnut = s.material((0.19, 0.10, 0.055), gloss=0.03, rough=0.3, texture=grain((30, 1.2, 1), 0.16))
    black = s.material((0.02, 0.02, 0.022), gloss=0.05, rough=0.2)
    grey = s.material((0.09, 0.09, 0.10), gloss=0.04, rough=0.3)
    brass = s.material((0.5, 0.33, 0.13), gloss=0.35, rough=0.25)
    room(s, wall, floor)
    for i, x in enumerate(np.arange(-2.6, 0.62, 0.075)):
        s.box((x, 0, -3.18), (x + 0.045, 2.75, -3.14), walnut, group=f"slats{i // 11}")
    # The cool strip is tucked behind the edge of the slats and washes the wall.
    strip = s.material((0.2, 0.3, 0.35), emit=(0.10, 0.26, 0.34))
    s.box((0.66, 0, -3.185), (0.675, 2.75, -3.165), strip, group="strip")
    s.light((0.69, 0.05, -3.13), (0, 2.65, 0), (0, 0, 0.16), (0.9, 2.1, 2.8))

    s.box((0.95, 0.30, -3.18), (2.95, 0.70, -2.76), black, group="desk")
    s.box((0.93, 0.70, -3.18), (2.97, 0.73, -2.74), walnut, group="desk")
    s.box((1.12, 0.73, -3.08), (1.34, 1.10, -2.86), grey, group="desk")  # a speaker
    s.ellipsoid((1.23, 0.85, -2.862), (0.075, 0.075, 0.012), black)
    s.ellipsoid((1.23, 1.01, -2.862), (0.032, 0.032, 0.010), black)
    s.cylinder((1.78, 0.73, -2.95), 0.07, 0.015, brass)
    s.cylinder((1.78, 0.74, -2.95), 0.008, 0.26, brass)
    shade = s.material((0.7, 0.5, 0.3), emit=(3.4, 1.9, 0.78))
    s.cylinder((1.78, 0.98, -2.95), 0.15, 0.19, shade, 0.10)
    s.light((1.91, 0.965, -2.82), (-0.26, 0, 0), (0, 0, -0.26), (15, 8.2, 3.3))
    s.light((1.69, 1.18, -2.86), (0.18, 0, 0), (0, 0, -0.18), (19, 10.5, 4.2))
    for y, a, b in ((1.62, 1.35, 2.75),):
        s.box((a, y, -3.19), (b, y + 0.028, -2.97), walnut, group="ledge")
    covers = [s.material(c) for c in ((0.2, 0.17, 0.13), (0.05, 0.08, 0.1), (0.2, 0.07, 0.04),
                                      (0.1, 0.1, 0.1))]
    books(s, 1.42, 1.85, 1.648, -3.17, 0.27, covers, rng, "ledge")
    pot = s.material((0.14, 0.13, 0.12))
    plant(s, (1.98, 1.648, -3.07), 0.34, GREENS, pot, rng, 40, 0.5, 0.24, "small")
    plant(s, (-1.72, 0, -2.62), 1.55, GREENS, pot, rng, 75, 0.27, 0.115)
    # A lamp low behind the tall plant grazes the slats.
    s.light((-2.35, 0.04, -3.10), (0, 0, 0.14), (1.1, 0, 0), (13, 7.4, 3.2))
    s.light((-1.0, 2.7, 0.4), (0, 0, -1.8), (2.0, 0, 0), (4.6, 4.3, 4.2))
    return s, CAMERA, {"exposure": 1.7, "warmth": 1.0}


def light_studio():
    """A pale panelled wall, one vase, soft side light."""
    rng = np.random.default_rng(31)
    s = Scene()
    wall = s.material((0.74, 0.725, 0.70), texture=mottled(0.01))
    floor = s.material((0.62, 0.58, 0.53))
    trim = s.material((0.77, 0.76, 0.745))
    room(s, wall, floor, back=-3.0)
    back = -3.0

    def panel(x0, x1, y0, y1, w=0.035):
        for a, b, c, d in ((x0, x1, y0, y0 + w), (x0, x1, y1 - w, y1), (x0, x0 + w, y0, y1),
                           (x1 - w, x1, y0, y1)):
            s.box((a, c, back), (b, d, back + 0.028), trim, group="trim")
    for x0, x1 in ((-2.75, -1.15), (-0.95, 0.95), (1.15, 2.75)):
        panel(x0, x1, 1.02, 2.5)
        panel(x0, x1, 0.18, 0.80)
    s.box((-4, 0.89, back), (4, 0.94, back + 0.045), trim, group="trim")
    s.box((-4, 0, back), (4, 0.12, back + 0.03), trim, group="trim")
    s.sky = lambda d: np.array([1, 1.02, 1.06], np.float32) * np.ones((len(d), 1), np.float32) * 1.5
    s.light((-3.4, 0.3, 1.9), (0, 0, -3.6), (0, 2.3, 0), (5.6, 5.6, 5.7))
    s.light((-1.6, 2.7, 0.4), (0, 0, -1.8), (3.2, 0, 0), (1.3, 1.25, 1.2))

    # A round table with a vase of dry branches at the right
    ash = s.material((0.60, 0.47, 0.34), texture=grain((1, 12, 1), 0.06))
    clay = s.material((0.56, 0.49, 0.42))
    s.cylinder((1.36, 0.66, -2.55), 0.36, 0.03, ash)
    s.cylinder((1.36, 0, -2.55), 0.05, 0.66, ash)
    s.ellipsoid((1.38, 0.84, -2.58), (0.125, 0.15, 0.125), clay)
    s.cylinder((1.38, 0.95, -2.58), 0.045, 0.08, clay, 0.055)
    twig = s.material((0.34, 0.25, 0.17))
    dry = [s.material(c) for c in ((0.62, 0.50, 0.36), (0.55, 0.42, 0.28), (0.70, 0.60, 0.46))]
    for branch in range(8):
        turn, lean = branch * 2.4, rng.uniform(0.16, 0.42)
        p = np.array([1.38, 1.02, -2.58])
        way = np.array([np.cos(turn) * lean, 1.0, np.sin(turn) * lean * 0.5])
        for i in range(12):
            way += np.array([np.cos(turn), -0.25, 0.3 * np.sin(turn)]) * 0.035
            step = way / np.linalg.norm(way) * 0.062
            s.leaf(p + step / 2, step * 0.6, np.array([0.0035, 0, 0]), twig, group="twigs")
            p = p + step
            if i > 3:
                for _ in range(3):
                    a = rng.normal(0, 1, 3) + way * 0.6
                    a *= rng.uniform(0.022, 0.042) / np.linalg.norm(a)
                    b = np.cross(a, rng.normal(0, 1, 3))
                    b *= 0.013 / np.linalg.norm(b)
                    s.leaf(p + a, a, b, dry[rng.integers(3)], group=f"dry{branch // 2}")
    s.ellipsoid((1.16, 0.735, -2.42), (0.055, 0.045, 0.055), clay)
    return s, CAMERA, {"exposure": 0.70, "warmth": 1.0}


def disc_blur(image, radius):
    """Blur as a lens does, so small lights become soft-edged discs."""
    size = int(np.ceil(radius)) * 2 + 3
    y, x = np.mgrid[:size, :size] - size // 2
    r = np.hypot(x, y)
    kernel = np.clip(radius + 0.5 - r, 0, 1) * (0.86 + 0.14 * (r / radius) ** 2)
    return cv2.filter2D(image, -1, (kernel / kernel.sum()).astype(np.float32),
                        borderType=cv2.BORDER_REFLECT)


def evening_city():
    """A city at dusk through a high window, far out of focus."""
    rng = np.random.default_rng(77)
    w, h, pad = 1920, 1080, 80
    W, H = w + 2 * pad, h + 2 * pad
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    stops = np.array([0, 0.30, 0.52, 0.66, 1.0])
    sky = np.array([(0.012, 0.022, 0.058), (0.035, 0.050, 0.115), (0.17, 0.115, 0.15),
                    (0.42, 0.20, 0.12), (0.12, 0.06, 0.05)])
    image = np.stack([np.interp(yy[:, 0], stops, sky[:, c]) for c in range(3)], 1)
    image = np.repeat(image[:, None].astype(np.float32), W, 1)
    side = np.linspace(-1, 1, W, dtype=np.float32)[None, :, None]
    image = cv2.GaussianBlur(image, (0, 0), 70)
    image *= 1.0 - 0.35 * side  # the sun set at the left

    lamps = np.array([(1.0, 0.62, 0.28), (1.0, 0.72, 0.42), (1.0, 0.85, 0.65), (0.75, 0.88, 1.0),
                      (1.0, 0.45, 0.18)])
    layers = ((0.54, 0.17, 95, 0.50, 1.6, 0.045, 12), (0.64, 0.20, 135, 0.22, 3.4, 0.055, 17),
              (0.80, 0.20, 210, 0.05, 8, 0.045, 23))
    for base, vary, wide, haze, glow, density, radius in layers:
        layer, cover = np.zeros_like(image), np.zeros((H, W, 1), np.float32)
        x = -40
        while x < W:
            bw = int(wide * rng.uniform(0.6, 1.35))
            top = int(H * (base - vary * rng.random() ** 1.6 + 0.05))
            tint = np.array([0.020, 0.022, 0.034]) * (1 - haze) + np.array([0.15, 0.085, 0.095]) * haze
            layer[top:, max(x, 0):x + bw] = tint * rng.uniform(0.8, 1.2)
            cover[top:, max(x, 0):x + bw] = 1
            tone = lamps[rng.choice(5, p=(0.3, 0.3, 0.2, 0.15, 0.05))]
            for wy in range(top + 12, H - 8, 19):
                for wx in range(max(x, 0) + 8, min(x + bw, W) - 10, 17):
                    if rng.random() < density:
                        layer[wy:wy + 5, wx:wx + 6] = tone * glow * rng.lognormal(0, 0.8) * 0.5
            x += bw + int(rng.uniform(-6, 26))
        layer, cover = disc_blur(layer, radius), disc_blur(cover, radius)
        image = image * (1 - cover.reshape(H, W, 1)) + layer
    # Street and traffic lights low down
    points = np.zeros_like(image)
    for _ in range(46):
        px, py = rng.integers(0, W - 4), int(H * rng.uniform(0.80, 1.0))
        colour = lamps[rng.integers(5)] if rng.random() < 0.8 else np.array([1.0, 0.10, 0.05])
        points[py:min(py + 5, H), px:px + 5] = colour * rng.lognormal(2.5, 0.6)
    image += disc_blur(points, 27)
    image += cv2.GaussianBlur(image, (0, 0), 60) * 0.16  # haze in the glass

    # The window: dark frames, nearer, so a softer edge; and a warm room reflection
    mask = np.ones((H, W, 1), np.float32)
    for centre in (0.215, 0.80):
        mask[:, int(W * centre) - 17:int(W * centre) + 17] = 0
    mask[int(H * 0.925):] = 0
    mask = cv2.GaussianBlur(mask, (0, 0), 7).reshape(H, W, 1)
    warm = np.exp(-((np.linspace(0, 1, W)[None, :, None] - 0.95) ** 2) * 9) * 0.05
    frame = np.array([0.013, 0.011, 0.012]) + warm * np.array([1.0, 0.55, 0.28])
    image = image * mask + (1 - mask) * frame
    glass = np.hypot((np.arange(W) - W * 0.93)[None] / 330, (np.arange(H) - H * 0.30)[:, None] / 250)
    image += np.exp(-glass ** 2)[..., None] * np.array([0.075, 0.042, 0.02]) * mask
    return image[pad:-pad, pad:-pad].astype(np.float32), {"exposure": 1.15, "warmth": 1.0}


def develop(light, exposure, warmth):
    """Turn linear light into a finished 1920x1080 picture with fine grain."""
    light = light * exposure * np.array([warmth, 1, 1 / warmth], np.float32)
    h, w = light.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    corner = ((x / w - 0.5) ** 2 + (y / h - 0.5) ** 2) * 2
    light = light * (1 - 0.22 * corner)[..., None]
    light = np.clip(light * (2.51 * light + 0.03) / (light * (2.43 * light + 0.59) + 0.14), 0, 1)
    light = light * 0.86 + light.mean(2, keepdims=True) * 0.14  # the curve above adds colour
    picture = light ** (1 / 2.2) * 255
    noise = np.random.default_rng(5).normal(0, 1, (h, w)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 0.6)
    picture += (noise / noise.std() * 1.15)[..., None]
    return Image.fromarray(np.clip(picture + 0.5, 0, 255).astype(np.uint8))


def save_background(name, picture):
    """Save at the best quality that stays under 300 KB."""
    for quality in range(93, 60, -2):
        data = io.BytesIO()
        picture.save(data, "JPEG", quality=quality, optimize=True, progressive=True)
        if data.tell() < 295_000:
            break
    (ASSETS / "backgrounds").mkdir(parents=True, exist_ok=True)
    (ASSETS / "backgrounds" / name).write_bytes(data.getvalue())
    print(name, f"{data.tell() // 1000} KB, quality {quality}", flush=True)


ROOMS = {"office": "01-bright-office.jpg", "light_studio": "02-light-studio.jpg",
         "warm_wall": "03-warm-wall.jpg", "bookshelf": "04-bookshelf.jpg",
         "dark_studio": "05-dark-studio.jpg"}
CITY = "06-evening-city.jpg"


def _part(job):
    name, size, samples, seed = job
    scene, camera, _ = globals()[name]()
    return render(scene.finish(), camera, size, samples, seed)


def draw_room(pool, name, quick):
    workers = os.cpu_count() or 4
    size, samples = ((320, 180), 4) if quick else ((640, 360), 8)
    parts = list(pool.map(_part, [(name, size, samples, 100 + i) for i in range(workers)]))
    light = np.mean(parts, 0).astype(np.float32)
    # The lens blur leaves no fine detail, so this removes only noise.
    light = cv2.GaussianBlur(light, (0, 0), 0.9 if quick else 1.4)
    light = cv2.bilateralFilter(np.sqrt(np.maximum(light, 0)), 0, 0.045, 5) ** 2
    light = cv2.resize(light, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    save_background(ROOMS[name], develop(np.maximum(light, 0), **globals()[name]()[2]))


def main(names):
    quick = "quick" in names
    names = [n for n in names if n != "quick"] or ["icon", "evening_city", *ROOMS]
    if "icon" in names:
        draw_icons()
    if "evening_city" in names:
        light, look = evening_city()
        save_background(CITY, develop(light, **look))
    rooms = [n for n in names if n in ROOMS]
    if rooms:
        with ProcessPoolExecutor() as pool:
            for name in rooms:
                draw_room(pool, name, quick)


# The icon: a person inside a lens, in front of a hill-and-sun background.


def _tile(size, scale):
    """One icon drawing. Small sizes drop detail and use heavier shapes."""
    n = size * scale
    small = size <= 24
    canvas = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    def circle(cx, cy, r, fill, on=draw):
        on.ellipse([(cx - r) * n, (cy - r) * n, (cx + r) * n, (cy + r) * n], fill=fill)

    ink, cream, coral, teal, deep = "#12263A", "#FFF4E0", "#FF6B4A", "#22B8A6", "#0E7C7B"
    edge = 0.0 if small else 0.03
    circle(0.5, 0.5, 0.5 - edge, ink)
    lens = 0.5 - edge - (0.075 if small else 0.07)

    scene = Image.new("RGBA", (n, n), teal)
    on = ImageDraw.Draw(scene)
    if small:
        on.rectangle([0, 0, n, n], fill=teal)
    else:
        circle(0.73, 0.30, 0.115, "#FFC857", on)
        circle(0.12, 0.98, 0.46, deep, on)
        circle(0.95, 1.02, 0.42, deep, on)
    # The person, with a clear cream outline like a cut-out
    head, neck = (0.40, 0.165) if not small else (0.385, 0.185)
    gap = 0.045 if not small else 0.0
    shoulder = 0.315 if not small else 0.33
    centre = 0.96 if not small else 0.98
    if gap:
        circle(0.5, centre, shoulder + gap, cream, on)
        circle(0.5, head, neck + gap, cream, on)
    body = coral if not small else cream
    circle(0.5, centre, shoulder, body, on)
    circle(0.5, head, neck, body, on)
    mask = Image.new("L", (n, n), 0)
    ImageDraw.Draw(mask).ellipse([(0.5 - lens) * n, (0.5 - lens) * n, (0.5 + lens) * n,
                                  (0.5 + lens) * n], fill=255)
    canvas.paste(scene, (0, 0), mask)
    return canvas.resize((size, size), Image.Resampling.BOX if small else Image.Resampling.LANCZOS)


def draw_icons():
    """icon.png, icon.ico, and the tray icons: in colour, and grey when not set up."""
    ASSETS.mkdir(exist_ok=True)

    def save(name, images):
        images[-1].save(ASSETS / name, "ICO", sizes=[i.size for i in images], append_images=images[:-1])

    draw = {size: _tile(size, 8) for size in (16, 20, 24, 32, 40, 48, 64, 128, 256, 512)}
    draw[512].save(ASSETS / "icon.png", optimize=True)
    save("icon.ico", [image for size, image in draw.items() if size <= 256])
    tray = [image for size, image in draw.items() if size <= 64]
    save("tray.ico", tray)
    grey = []
    for image in tray:
        alpha = image.getchannel("A")
        plain = image.convert("L").point(lambda v: 60 + v * 0.7)
        grey.append(Image.merge("RGBA", (plain, plain, plain, alpha)))
    save("tray-off.ico", grey)
    print("icons")


if __name__ == "__main__":
    main(sys.argv[1:])
