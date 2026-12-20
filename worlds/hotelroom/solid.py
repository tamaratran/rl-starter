"""Ray-trace boxes, round rods and tapered cans into a picture with a depth buffer."""

import numpy as np

WIDTH, ROOM, HEIGHT = 960, 540, 640
FINE = 2  # traced this many times larger, then shrunk, for smooth edges
FOCAL = 1000.0  # the far wall is this far away, so a unit there is one pixel
MIDDLE = (480.0, 250.0)  # where the guest's eye looks straight ahead
LAMP = np.array([-0.4, -0.75, -0.52]) / np.linalg.norm([-0.4, -0.75, -0.52])


def rays():
    xs, ys = np.meshgrid(
        (np.arange(WIDTH * FINE) + 0.5) / FINE - MIDDLE[0],
        (np.arange(HEIGHT * FINE) + 0.5) / FINE - MIDDLE[1],
    )
    way = np.stack([xs / FOCAL, ys / FOCAL, np.ones_like(xs)], -1)
    return (way / np.linalg.norm(way, axis=-1, keepdims=True)).astype(np.float32)


WAY = rays()  # x to the right, y down, z away from the eye, which is at the origin


def window(points, margin=0.0):
    """The patch of picture that points in the room, grown by a margin, can touch."""
    points = np.asarray(points, float)
    deep = np.maximum(points[:, 2] - margin, 1.0)
    spots = (points[:, :2] / deep[:, None] * FOCAL + MIDDLE) * FINE
    grow = margin / deep.min() * FOCAL * FINE + 2
    x0, y0 = np.floor(spots.min(axis=0) - grow).astype(int)
    x1, y1 = np.ceil(spots.max(axis=0) + grow).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, WIDTH * FINE), min(y1, HEIGHT * FINE)
    return (slice(y0, y1), slice(x0, x1)) if x0 < x1 and y0 < y1 else None


def paint(canvas, depth, patch, reach, normal_at, color):
    hit = reach < depth[patch]
    if not hit.any():
        return
    spot = WAY[patch][hit] * reach[hit, None]
    normal = normal_at(spot)
    tint = color(spot) if callable(color) else np.asarray(color, float)
    lit = (
        0.6 + 0.52 * np.clip(normal @ LAMP, 0, 1) + 0.06 * np.clip(-normal[:, 2], 0, 1)
    )
    canvas[patch][hit] = np.clip(tint * lit[:, None], 0, 255)
    depth[patch][hit] = reach[hit]


def box(canvas, depth, low, high, color):
    low, high = np.minimum(low, high).astype(float), np.maximum(low, high).astype(float)
    corners = [
        (x, y, z)
        for x in (low[0], high[0])
        for y in (low[1], high[1])
        for z in (low[2], high[2])
    ]
    patch = window(corners)
    if patch is None:
        return
    way = WAY[patch]
    with np.errstate(divide="ignore", invalid="ignore"):
        first, second = low / way, high / way
    enter = np.minimum(first, second)
    side = enter.argmax(axis=-1)
    enter = enter.max(axis=-1)
    leave = np.maximum(first, second).min(axis=-1)
    reach = np.where((enter < leave) & (enter > 0), enter, np.inf)
    flat = side[reach < depth[patch]]

    def face(spot):
        normal = np.zeros_like(spot)
        rows = np.arange(len(spot))
        normal[rows, flat] = -np.sign(spot[rows, flat])  # the eye is at the origin
        return normal

    paint(canvas, depth, patch, reach, face, color)


def rod(canvas, depth, a, b, radius, color):
    """A round-ended rod from a to b; a ball when they are the same point."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    patch = window([a, b], radius)
    if patch is None:
        return
    way = WAY[patch].astype(float)
    ba, oa = b - a, -a
    baba = ba @ ba

    def ball(off):
        along = way @ off
        inside = along**2 - (off @ off - radius**2)
        return np.where(inside > 0, -along - np.sqrt(np.abs(inside)), np.inf)

    reach = ball(oa)
    if baba > 1e-9:
        bard, rdoa, baoa = way @ ba, way @ oa, ba @ oa
        A = baba - bard**2
        B = baba * rdoa - baoa * bard
        C = baba * (oa @ oa) - baoa**2 - radius**2 * baba
        h = B * B - A * C
        with np.errstate(invalid="ignore", divide="ignore"):
            t = (-B - np.sqrt(np.abs(h))) / A
        along = baoa + t * bard
        body = np.where((h >= 0) & (along > 0) & (along < baba), t, np.inf)
        reach = np.minimum(np.minimum(reach, body), ball(-b))
    reach = np.where(reach > 0, reach, np.inf)

    def skin(spot):
        pa = spot - a
        along = np.clip(pa @ ba / baba, 0, 1) if baba > 1e-9 else np.zeros(len(pa))
        return (pa - along[:, None] * ba) / radius

    paint(canvas, depth, patch, reach, skin, color)


def egg(canvas, depth, middle, radii, color):
    """A ball squashed or stretched along the room's three directions."""
    middle, radii = np.asarray(middle, float), np.asarray(radii, float)
    corners = [
        middle + radii * (i, j, k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)
    ]
    patch = window(corners)
    if patch is None:
        return
    way = WAY[patch].astype(float) / radii
    off = -middle / radii
    a = (way * way).sum(axis=-1)
    b = way @ off
    inside = b * b - a * (off @ off - 1)
    reach = np.where(inside > 0, (-b - np.sqrt(np.abs(inside))) / a, np.inf)
    reach = np.where(reach > 0, reach, np.inf)

    def skin(spot):
        normal = (spot - middle) / radii**2
        return normal / np.linalg.norm(normal, axis=1, keepdims=True)

    paint(canvas, depth, patch, reach, skin, color)


def can(canvas, depth, x, z, foot, top, wide, narrow, color):
    """An upright can standing at height `foot`, `wide` there and `narrow` at `top`."""
    rim = max(wide, narrow)
    corners = [
        (x + i, y, z + k) for i in (-rim, rim) for y in (foot, top) for k in (-rim, rim)
    ]
    patch = window(corners)
    if patch is None:
        return
    way = WAY[patch].astype(float)
    slope = (narrow - wide) / (foot - top)  # per unit climbed
    m = wide + slope * foot
    a = way[..., 0] ** 2 + way[..., 2] ** 2 - (slope * way[..., 1]) ** 2
    b = 2 * (-(x * way[..., 0] + z * way[..., 2]) + m * slope * way[..., 1])
    c = x * x + z * z - m * m
    inside = b * b - 4 * a * c
    with np.errstate(invalid="ignore", divide="ignore"):
        reach = (-b - np.sqrt(np.abs(inside))) / (2 * a)
    level = reach * way[..., 1]
    side = np.where(
        (inside >= 0) & (level <= foot) & (level >= top) & (reach > 0), reach, np.inf
    )

    def wall(spot):
        normal = spot - (x, 0, z)
        normal[:, 1] = 0
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        normal[:, 1] = slope
        return normal / np.linalg.norm(normal, axis=1, keepdims=True)

    paint(canvas, depth, patch, side, wall, color)
    for level, wide_here, up in ((top, narrow, -1.0), (foot, wide, 1.0)):
        with np.errstate(divide="ignore", invalid="ignore"):
            reach = level / way[..., 1]
        off = (reach * way[..., 0] - x) ** 2 + (reach * way[..., 2] - z) ** 2
        lid = np.where((off <= wide_here**2) & (reach > 0), reach, np.inf)
        paint(
            canvas,
            depth,
            patch,
            lid,
            lambda spot, up=up: np.tile([0.0, up, 0.0], (len(spot), 1)),
            color,
        )


def shadow(canvas, depth, axis, level, middle, reach, strength=0.38):
    """Dim a flat surface (a floor at height `level`, or a wall that far away) round a point."""
    other = [k for k in range(3) if k != axis]
    corners = []
    for i in (-1.4, 1.4):
        for k in (-1.4, 1.4):
            point = np.zeros(3)
            point[axis] = level
            point[other] = middle[0] + i * reach[0], middle[1] + k * reach[1]
            corners.append(point)
    patch = window(corners)
    if patch is None:
        return
    way = WAY[patch].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        far = level / way[..., axis]
    on = np.abs(far - depth[patch]) < 1.5
    spot = way[..., other] * far[..., None]
    gap = np.hypot(
        (spot[..., 0] - middle[0]) / reach[0], (spot[..., 1] - middle[1]) / reach[1]
    )
    dark = np.where(on, strength * np.clip((1.3 - gap) / 0.6, 0, 1), 0.0)
    canvas[patch] *= (1 - dark)[..., None]
