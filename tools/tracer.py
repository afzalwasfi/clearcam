"""A small path tracer in numpy, used only to make the default backgrounds.

It gives real soft light, shadows and lens blur. Units are metres, y is up and
the camera looks towards -z. Colours are linear light.
"""

import numpy as np

F = np.float32
FAR = F(1e9)


def _unit(v):
    return v / np.sqrt((v * v).sum(-1, keepdims=True) + 1e-20)


class Scene:
    """Boxes, cylinders, ellipsoids and leaves, sorted into groups that are
    skipped when a ray misses the group's bounding box."""

    def __init__(self):
        self.groups = []  # [kind, parameters..., material ids]
        self.materials = []
        self.lights = []  # rectangles: corner, side, side, colour
        self.sun = None  # (direction to sun, colour, softness, mask(points, directions) or None)
        self.sky = lambda d: np.zeros_like(d)
        self._open = {}

    def material(self, colour, emit=0.0, gloss=0.0, rough=0.1, texture=None):
        """gloss: how much is mirrored head-on. texture(points) scales colour."""
        self.materials.append((np.array(colour, F), np.broadcast_to(np.array(emit, F), 3),
                               gloss, rough, texture))
        return len(self.materials) - 1

    def box(self, low, high, material, turn=0.0, group="main"):
        """An upright box, turned by `turn` radians about its own centre."""
        low, high = np.array(low, F), np.array(high, F)
        self._add("box", group, np.concatenate([(low + high) / 2, (high - low) / 2,
                                                [np.cos(turn), np.sin(turn)]]), material)

    def cylinder(self, base, radius, height, material, top_radius=None, group="round"):
        """An upright cylinder, or cone if the top radius differs."""
        top = radius if top_radius is None else top_radius
        self._add("cylinder", group, np.array([*base, radius, top, height]), material)

    def ellipsoid(self, centre, radii, material, group="round"):
        self._add("ellipsoid", group, np.array([*centre, *radii]), material)

    def leaf(self, centre, along, across, material, group="leaves"):
        """A flat pointed leaf given by its centre and two half-axes."""
        self._add("leaf", group, np.concatenate([centre, along, across]), material)

    def light(self, corner, side_a, side_b, colour):
        """An invisible rectangular light, shining to cross(side_a, side_b)."""
        self.lights.append([np.array(v, F) for v in (corner, side_a, side_b, colour)])

    def _add(self, kind, group, values, material):
        self._open.setdefault((kind, group), []).append((values, material))

    def finish(self):
        for (kind, _), items in self._open.items():
            p = np.array([v for v, _ in items], F)
            ids = np.array([m for _, m in items], np.int32)
            if kind == "box":
                reach = np.stack([p[:, 3] * abs(p[:, 6]) + p[:, 5] * abs(p[:, 7]), p[:, 4],
                                  p[:, 3] * abs(p[:, 7]) + p[:, 5] * abs(p[:, 6])], 1)
                low, high = p[:, :3] - reach, p[:, :3] + reach
            elif kind == "cylinder":
                r = np.maximum(p[:, 3], p[:, 4])
                low = np.stack([p[:, 0] - r, p[:, 1], p[:, 2] - r], 1)
                high = np.stack([p[:, 0] + r, p[:, 1] + p[:, 5], p[:, 2] + r], 1)
            elif kind == "ellipsoid":
                low, high = p[:, :3] - p[:, 3:6], p[:, :3] + p[:, 3:6]
            else:
                reach = abs(p[:, 3:6]) + abs(p[:, 6:9])
                low, high = p[:, :3] - reach, p[:, :3] + reach
            self.groups.append((kind, p, ids, low.min(0) - 1e-4, high.max(0) + 1e-4))
        self.colour = np.array([m[0] for m in self.materials], F)
        self.emit = np.array([m[1] for m in self.materials], F)
        self.gloss = np.array([m[2] for m in self.materials], F)
        self.rough = np.array([m[3] for m in self.materials], F)
        return self

    # Rays: o and d are (n, 3)

    def hit(self, o, d, limit=None, any_hit=False):
        """Nearest hit: distance, normal and material. Or just whether blocked."""
        n = len(o)
        best = np.full(n, FAR, F) if limit is None else limit.astype(F).copy()
        start = best.copy()
        normal = np.zeros((n, 3), F)
        material = np.full(n, -1, np.int32)
        inverse = 1 / np.where(abs(d) < 1e-9, 1e-9, d)
        for kind, p, ids, low, high in self.groups:
            a, b = (low - o) * inverse, (high - o) * inverse
            near = np.minimum(a, b).max(1)
            far = np.maximum(a, b).min(1)
            index = np.flatnonzero((far >= np.maximum(near, 0)) & (near < best))
            if not len(index):
                continue
            t, which = _KINDS[kind](p, o[index], d[index])
            closer = t < best[index]
            index, t, which = index[closer], t[closer], which[closer]
            best[index] = t
            if not any_hit:
                normal[index] = _normal(kind, p[which], o[index] + d[index] * t[:, None])
                material[index] = ids[which]
        if any_hit:
            return best < start
        flip = (normal * d).sum(1) > 0
        normal[flip] *= -1
        return best, normal, material


def _boxes(p, o, d):
    q = o[None] - p[:, None, :3]
    c, s = p[:, None, 6], p[:, None, 7]
    ox, oz = q[..., 0] * c + q[..., 2] * s, q[..., 2] * c - q[..., 0] * s
    dx, dz = d[None, :, 0] * c + d[None, :, 2] * s, d[None, :, 2] * c - d[None, :, 0] * s
    near, far = np.full(ox.shape, -FAR, F), np.full(ox.shape, FAR, F)
    for oo, dd, half in ((ox, dx, p[:, None, 3]), (q[..., 1], d[None, :, 1], p[:, None, 4]),
                         (oz, dz, p[:, None, 5])):
        inv = 1 / np.where(abs(dd) < 1e-9, F(1e-9), dd)
        mid, wide = -oo * inv, half * abs(inv)
        near, far = np.maximum(near, mid - wide), np.minimum(far, mid + wide)
    t = np.where(near > 1e-4, near, far)
    return _first(np.where((far >= near) & (t > 1e-4), t, FAR))


def _ellipsoids(p, o, d):
    q, e = (o[None] - p[:, None, :3]) / p[:, None, 3:6], d[None] / p[:, None, 3:6]
    a, b, c = (e * e).sum(-1), (q * e).sum(-1), (q * q).sum(-1) - 1
    root = b * b - a * c
    s = np.sqrt(np.maximum(root, 0))
    t = np.where((-b - s) / a > 1e-4, (-b - s) / a, (-b + s) / a)
    return _first(np.where((root > 0) & (t > 1e-4), t, FAR))


def _cylinders(p, o, d):
    q = o[None] - p[:, None, :3]
    r0, height = p[:, None, 3], p[:, None, 5]
    k = (p[:, None, 4] - r0) / height
    rr = r0 + k * q[..., 1]
    dy = d[None, :, 1]
    a = d[None, :, 0] ** 2 + d[None, :, 2] ** 2 - (k * dy) ** 2
    b = q[..., 0] * d[None, :, 0] + q[..., 2] * d[None, :, 2] - rr * k * dy
    c = q[..., 0] ** 2 + q[..., 2] ** 2 - rr * rr
    a = np.where(abs(a) < 1e-9, F(1e-9), a)
    root = b * b - a * c
    s = np.sqrt(np.maximum(root, 0))
    best = np.full(b.shape, FAR, F)
    for t in ((-b - s) / a, (-b + s) / a):
        y = q[..., 1] + t * dy
        best = np.where((root > 0) & (t > 1e-4) & (y >= 0) & (y <= height) & (t < best), t, best)
    inv = 1 / np.where(abs(dy) < 1e-9, F(1e-9), dy)
    for y, r in ((0, r0), (height, p[:, None, 4])):
        t = (y - q[..., 1]) * inv
        x, z = q[..., 0] + t * d[None, :, 0], q[..., 2] + t * d[None, :, 2]
        best = np.where((t > 1e-4) & (x * x + z * z <= r * r) & (t < best), t, best)
    return _first(best)


def _leaves(p, o, d):
    along, across = p[:, 3:6], p[:, 6:9]
    normal = _unit(np.cross(along, across))
    down = normal @ d.T
    t = ((p[:, :3] * normal).sum(1)[:, None] - normal @ o.T) / np.where(abs(down) < 1e-9, 1e-9, down)
    q = o[None] + d[None] * t[..., None] - p[:, None, :3]
    u = (q * along[:, None]).sum(-1) / (along * along).sum(1)[:, None]
    v = (q * across[:, None]).sum(-1) / (across * across).sum(1)[:, None]
    inside = (abs(u) < 1) & (abs(v) < (1 - u * u) * (1 - 0.25 * u))
    return _first(np.where(inside & (t > 1e-4), t, FAR).astype(F))


_KINDS = {"box": _boxes, "ellipsoid": _ellipsoids, "cylinder": _cylinders, "leaf": _leaves}


def _first(t):
    which = t.argmin(0)
    return t[which, np.arange(t.shape[1])], which


def _normal(kind, p, x):
    if kind == "leaf":
        return _unit(np.cross(p[:, 3:6], p[:, 6:9]))
    q = x - p[:, :3]
    if kind == "ellipsoid":
        return _unit(q / p[:, 3:6] ** 2)
    if kind == "cylinder":
        k = (p[:, 4] - p[:, 3]) / p[:, 5]
        side = _unit(np.stack([q[:, 0], -k * (p[:, 3] + k * q[:, 1]), q[:, 2]], 1))
        cap = (abs(q[:, 1]) < 2e-4) | (abs(q[:, 1] - p[:, 5]) < 2e-4)
        side[cap] = (0, 1, 0)
        return side
    c, s = p[:, 6], p[:, 7]
    local = np.stack([q[:, 0] * c + q[:, 2] * s, q[:, 1], q[:, 2] * c - q[:, 0] * s], 1)
    ratio = local / p[:, 3:6]
    axis = abs(ratio).argmax(1)
    n = np.zeros_like(local)
    rows = np.arange(len(n))
    n[rows, axis] = np.sign(ratio[rows, axis])
    return np.stack([n[:, 0] * c - n[:, 2] * s, n[:, 1], n[:, 0] * s + n[:, 2] * c], 1)


def _around(axis, spread, rng):
    """Directions near `axis`; spread is the radius of a disc one unit away."""
    helper = np.where(abs(axis[:, :1]) > 0.9, np.array([[0, 1, 0]], F), np.array([[1, 0, 0]], F))
    a = _unit(np.cross(axis, helper))
    b = np.cross(axis, a)
    r, angle = np.sqrt(rng.random(len(axis), F)) * spread, rng.random(len(axis), F) * F(2 * np.pi)
    return _unit(axis + a * (r * np.cos(angle))[:, None] + b * (r * np.sin(angle))[:, None])


def _diffuse(normal, rng):
    z = 1 - 2 * rng.random(len(normal), F)
    angle, r = rng.random(len(normal), F) * F(2 * np.pi), np.sqrt(np.maximum(0, 1 - z * z))
    return _unit(normal + np.stack([r * np.cos(angle), r * np.sin(angle), z], 1) * F(0.999))


def _shade(scene, o, d, rng, bounces):
    n = len(o)
    total, weight = np.zeros((n, 3), F), np.ones((n, 3), F)
    rows = np.arange(n)
    for bounce in range(bounces):
        t, normal, material = scene.hit(o, d)
        missed = material < 0
        light = np.where(missed[:, None], scene.sky(d), 0).astype(F)
        light[~missed] = scene.emit[material[~missed]]
        light = light * weight
        if bounce:  # caps the rare very bright sparkle
            light = np.minimum(light, 4)
        total[rows] += light
        keep = ~missed
        if not keep.any():
            break
        o, d, t = o[keep], d[keep], t[keep]
        normal, material, weight, rows = normal[keep], material[keep], weight[keep], rows[keep]
        x = o + d * t[:, None]
        colour = scene.colour[material].copy()
        for m in np.unique(material):
            texture = scene.materials[m][4]
            if texture:
                here = material == m
                colour[here] *= texture(x[here])
        o = x + normal * F(1e-3)
        cosine = -(d * normal).sum(1)
        base = scene.gloss[material]
        shine = np.where(base > 0, base + (1 - base) * np.clip(1 - cosine, 0, 1) ** 5 * 0.6, 0)
        mirrored = rng.random(len(o), F) < shine
        weight = np.where(mirrored[:, None], weight, weight * colour)

        diffuse = np.flatnonzero(~mirrored)
        if len(diffuse):
            total_direct = _direct(scene, o[diffuse], normal[diffuse], rng) * weight[diffuse]
            total[rows[diffuse]] += np.minimum(total_direct, 12 if bounce == 0 else 4)
        reflected = _unit(d + 2 * cosine[:, None] * normal)
        rough = _around(reflected, scene.rough[material], rng)
        d = np.where(mirrored[:, None], rough, _diffuse(normal, rng)).astype(F)
    return total


def _direct(scene, x, normal, rng):
    light = np.zeros_like(x)
    if scene.lights:
        pick = rng.integers(0, len(scene.lights), len(x))
        corner, a, b, colour = (np.array([l[i] for l in scene.lights], F)[pick] for i in range(4))
        to = corner + a * rng.random((len(x), 1), F) + b * rng.random((len(x), 1), F) - x
        square = (to * to).sum(1)
        distance = np.sqrt(square)
        to = to / distance[:, None]
        area = np.cross(a, b)
        amount = (np.maximum((to * normal).sum(1), 0) * np.maximum(-(to * area).sum(1), 0)
                  / np.maximum(square, 0.02) / np.pi * len(scene.lights))
        use = np.flatnonzero(amount > 1e-6)
        if len(use):
            blocked = scene.hit(x[use], to[use], distance[use] - F(2e-3), any_hit=True)
            use = use[~blocked]
            light[use] += colour[use] * amount[use, None]
    if scene.sun:
        direction, colour, soft, mask = scene.sun
        axis = np.broadcast_to(_unit(np.array(direction, F)), x.shape)
        to = _around(axis, F(soft), rng)
        amount = (to * normal).sum(1)
        use = np.flatnonzero(amount > 1e-4)
        if len(use):
            blocked = scene.hit(x[use], to[use], np.full(len(use), 1.2, F), any_hit=True)
            use = use[~blocked]
            through = mask(x[use], to[use]) if mask else np.ones(len(use), F)
            light[use] += np.array(colour, F) * (amount[use] * through)[:, None]
    return light


def render(scene, camera, size, samples, seed=1, bounces=4):
    """Average `samples` rays a pixel. camera: eye, target, fov, focus, aperture."""
    width, height = size
    rng = np.random.default_rng(seed)
    eye = np.array(camera["eye"], F)
    forward = _unit(np.array(camera["target"], F) - eye)
    right = _unit(np.cross(forward, np.array([0, 1, 0], F)))
    up = np.cross(right, forward)
    half = np.tan(np.radians(camera["fov"]) / 2)
    image = np.zeros((height * width, 3), np.float64)
    tile = 32
    ys, xs = np.mgrid[:height, :width].astype(np.int32)
    blocks = [(y, x) for y in range(0, height, tile) for x in range(0, width, tile)]
    for y, x in blocks:
        py = np.repeat(ys[y:y + tile, x:x + tile].ravel(), 4)
        px = np.repeat(xs[y:y + tile, x:x + tile].ravel(), 4)
        n, where = len(px), py.astype(np.int64) * width + px
        for _ in range(max(1, samples // 4)):
            u = (px + rng.random(n, F) - width / 2) / (width / 2) * half
            v = -(py + rng.random(n, F) - height / 2) / (width / 2) * half
            ray = forward + right * u[:, None].astype(F) + up * v[:, None].astype(F)
            r = np.sqrt(rng.random(n, F)) * F(camera["aperture"] / 2)
            angle = rng.random(n, F) * F(2 * np.pi)
            lens = right * (r * np.cos(angle))[:, None] + up * (r * np.sin(angle))[:, None]
            focus = ray * F(camera["focus"])
            light = _shade(scene, (eye + lens).astype(F), _unit(focus - lens).astype(F), rng, bounces)
            light = np.nan_to_num(light)
            np.add.at(image, where, light)
    return (image / (max(1, samples // 4) * 4)).reshape(height, width, 3).astype(F)
