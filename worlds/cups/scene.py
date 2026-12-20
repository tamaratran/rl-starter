"""Ray-trace the table: plastic cups, a ball and two arms under a lamp, seen from a seat."""

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 480, 300
FINE = 2  # traced this many times larger, then shrunk, for smooth edges
# Centimetres: x to the right, y up from the table top, z away from the watcher.
SPACING = 11.5  # between the centres of neighbouring places
WIDE, NARROW, TALL = 4.3, 3.1, 9.6  # a cup's mouth and base radii, and its height
LIFT = 11.0
ROUND = 2.1  # the ball
EYE = np.array([0.0, 62.0, -120.0])
AIM = np.array([0.0, 7.0, 4.0])
FOCAL = 4.6  # in half frame heights
LAMP = np.array([-0.35, 0.86, -0.38]) / np.linalg.norm([-0.35, 0.86, -0.38])
FAR = 34.0  # the table's far edge
CUP, BALL, SKIN, CUFF = (
    np.array([205.0, 40, 46]),
    np.array([246.0, 214, 60]),
    np.array([224.0, 172, 138]),
    np.array([52.0, 60, 84]),
)


def rays():
    ahead = (AIM - EYE) / np.linalg.norm(AIM - EYE)
    right = np.cross([0.0, 1.0, 0.0], ahead)
    right /= np.linalg.norm(right)
    up = np.cross(ahead, right)
    height, width = HEIGHT * FINE, WIDTH * FINE
    xs, ys = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    across = (xs - width / 2) / (height / 2)
    down = (ys - height / 2) / (height / 2)
    way = ahead * FOCAL + across[..., None] * right - down[..., None] * up
    way /= np.linalg.norm(way, axis=-1, keepdims=True)
    return way, (right, up, ahead)


WAY, AXES = rays()


def see(point):
    """Where a point in the room lands in the traced picture."""
    off = np.asarray(point, float) - EYE
    right, up, ahead = AXES
    half = HEIGHT * FINE / 2
    depth = off @ ahead
    return (
        WIDTH * FINE / 2 + half * FOCAL * (off @ right) / depth,
        half - half * FOCAL * (off @ up) / depth,
        depth,
    )


def window(points, margin):
    """The patch of picture a solid can touch."""
    spots = np.array([see(p) for p in points])
    reach = margin * HEIGHT * FINE / 2 * FOCAL / spots[:, 2].min() + 2
    x0, y0 = np.floor(spots[:, :2].min(axis=0) - reach).astype(int)
    x1, y1 = np.ceil(spots[:, :2].max(axis=0) + reach).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, WIDTH * FINE), min(y1, HEIGHT * FINE)
    return (slice(y0, y1), slice(x0, x1)) if x0 < x1 and y0 < y1 else None


def glow(normal, color, gloss):
    lit = np.clip(normal @ LAMP, 0, 1)
    half = LAMP - AXES[2]
    half /= np.linalg.norm(half)
    shine = gloss * np.clip(normal @ half, 0, 1) ** 40
    sky = 0.08 * np.clip(normal[:, 1], 0, 1)
    return np.clip(
        color * (0.42 + 0.66 * lit + sky)[:, None] + 255 * shine[:, None], 0, 255
    )


def paint(canvas, depth, patch, reach, normal_at, color, gloss):
    hit = reach < depth[patch]
    if hit.any():
        way = WAY[patch][hit]
        spot = EYE + way * reach[hit, None]
        tint = color(spot) if callable(color) else color
        canvas[patch][hit] = glow(normal_at(spot), tint, gloss)
        depth[patch][hit] = reach[hit]


def trace_cup(canvas, depth, x, z, base):
    """An upturned cup: mouth on the table (or lifted to `base`), narrow end up."""
    patch = window([(x, base, z), (x, base + TALL, z)], WIDE)
    if patch is None:
        return
    way = WAY[patch]
    slope = (NARROW - WIDE) / TALL
    off = EYE - (x, base, z)
    wide = WIDE + slope * off[1]
    a = way[..., 0] ** 2 + way[..., 2] ** 2 - (slope * way[..., 1]) ** 2
    b = 2 * (off[0] * way[..., 0] + off[2] * way[..., 2] - slope * way[..., 1] * wide)
    c = off[0] ** 2 + off[2] ** 2 - wide**2
    inside = b * b - 4 * a * c
    with np.errstate(invalid="ignore", divide="ignore"):
        reach = (-b - np.sqrt(np.abs(inside))) / (2 * a)
    up = off[1] + reach * way[..., 1]
    side = np.where(
        (inside >= 0) & (up >= 0) & (up <= TALL) & (reach > 0), reach, np.inf
    )

    def wall(spot):
        flat = spot - (x, 0, z)
        flat[:, 1] = 0
        flat /= np.linalg.norm(flat, axis=1, keepdims=True)
        flat[:, 1] = -slope
        return flat / np.linalg.norm(flat, axis=1, keepdims=True)

    def ribbed(spot):  # a rolled lip at the mouth and a ridge below the base
        up = spot[:, 1] - base
        return (
            CUP * np.where((up < 0.9) | (np.abs(up - 7.6) < 0.25), 0.86, 1.0)[:, None]
        )

    paint(canvas, depth, patch, side, wall, ribbed, 0.35)
    with np.errstate(divide="ignore"):
        reach = (TALL - off[1]) / way[..., 1]
    flat = (off[0] + reach * way[..., 0]) ** 2 + (off[2] + reach * way[..., 2]) ** 2
    lid = np.where(flat <= NARROW**2, reach, np.inf)

    def top(spot):
        return np.tile([0.0, 1.0, 0.0], (len(spot), 1))

    def rimmed(spot):
        far = np.hypot(spot[:, 0] - x, spot[:, 2] - z)
        return CUP * np.where(far > NARROW * 0.8, 1.08, 0.9)[:, None]

    paint(canvas, depth, patch, lid, top, rimmed, 0.2)


def trace_limb(canvas, depth, a, b, radius, color, gloss=0.05):
    """A round-ended limb from a to b; a ball when they are the same point."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    patch = window([a, b], radius)
    if patch is None:
        return
    way = WAY[patch]
    ba, oa = b - a, EYE - a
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
        reach = np.minimum(np.minimum(reach, body), ball(EYE - b))

    def skin(spot):
        pa = spot - a
        along = np.clip(pa @ ba / baba, 0, 1) if baba > 1e-9 else np.zeros(len(pa))
        return (pa - along[:, None] * ba) / radius

    paint(canvas, depth, patch, reach, skin, color, gloss)


def arm(x, z, base, side):
    """Limbs of a hand gripping a cup's top, on an arm reaching over from across the table."""
    top = np.array([x, base + TALL, z])
    elbow = np.array([side * 15 + x * 0.6, 40.0, 62.0])
    wrist = top + (side * 2.2, 3.6, 3.4)
    cuff = elbow + (wrist - elbow) * 0.62
    limbs = [(elbow, cuff, 3.1, CUFF), (cuff, wrist, 2.2, SKIN)]
    limbs.append((wrist, top + (0, 2.2, -0.4), 2.4, SKIN))
    for turn in (-1.25, -0.45, 0.35, 1.15):  # fingers down the side facing the watcher
        knuckle = top + (2.6 * np.sin(turn), 2.0, -2.2 * np.cos(turn))
        tip = top + (3.7 * np.sin(turn), -1.5, -3.4 * np.cos(turn))
        limbs += [
            (top + (0, 2.3, -0.6), knuckle, 0.85, SKIN),
            (knuckle, tip, 0.8, SKIN),
        ]
    thumb = top + (side * 3.5, -1.4, 2.4)
    limbs.append((wrist + (0, -1.0, -0.6), thumb, 0.95, SKIN))
    return limbs


def shadow(dim, a, b, wide_a, wide_b, blur, strength=1.0):
    """Dim the table where a solid between a and b blocks the lamp."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a = np.array([a[0], 0.0, a[2]]) - LAMP * [1, 0, 1] * a[1] / LAMP[1]
    b = np.array([b[0], 0.0, b[2]]) - LAMP * [1, 0, 1] * b[1] / LAMP[1]
    patch = window([a, b], max(wide_a, wide_b) + blur)
    if patch is None:
        return
    spot = SPOT[patch]
    a, b = a[[0, 2]], b[[0, 2]]
    ba = b - a
    pa = spot - a
    along = np.clip(pa @ ba / max(ba @ ba, 1e-9), 0, 1)
    gap = np.linalg.norm(pa - along[..., None] * ba, axis=-1)
    edge = wide_a + (wide_b - wide_a) * along
    dark = strength * np.clip((edge + blur - gap) / (2 * blur), 0, 1)
    dim[patch] = np.maximum(dim[patch], dark)


def wood(spot):
    """The table top: planks running away from the watcher, with grain."""
    x, z = spot[..., 0], spot[..., 1]
    plank = np.floor((x + 200) / 13.0)
    grain = np.sin(z * 0.9 + plank * 5.1 + 2.2 * np.sin(x * 1.7 + plank)) * 0.5 + 0.5
    tone = 0.92 + 0.06 * np.sin(plank * 12.9898) + 0.05 * grain
    seam = np.abs((x + 200) % 13.0 - 6.5) > 6.32
    tone = np.where(seam, tone * 0.72, tone)
    pool = 1.05 - 0.0045 * np.hypot(x + 6, z - 2)  # the lamp's pool of light
    return np.array([176.0, 124, 78]) * (tone * pool)[..., None]


def empty():
    """The bare table and the wall behind it, traced once."""
    with np.errstate(divide="ignore"):
        reach = -EYE[1] / WAY[..., 1]
    spot = EYE[[0, 2]] + WAY[..., [0, 2]] * reach[..., None]
    on_table = (reach > 0) & (spot[..., 1] < FAR)
    rise = np.clip(-WAY[..., 1] * 2.2 + 0.25, 0, 1)
    wall = np.array([44.0, 40, 52]) * (0.55 + 0.6 * rise)[..., None]
    canvas = np.where(on_table[..., None], wood(spot), wall)
    return spot, on_table, canvas, np.where(on_table, reach, np.inf)


SPOT, ON_TABLE, BARE, REACH = empty()


def render(cups, hands=(), ball=None):
    """One frame. `cups` are (x, z, base) in cm; `hands` are (cup, side); `ball` is (x, z)."""
    limbs = [limb for c, side in hands for limb in arm(*cups[c], side)]
    dim = np.zeros(REACH.shape)
    for x, z, base in cups:
        low, high = (x, base, z), (x, base + TALL, z)
        shadow(dim, low, high, WIDE, NARROW, 0.5 + 0.12 * base)
        if base == 0:  # the dark line where a resting mouth meets the wood
            shadow(dim, (x, 0, z), (x, 0, z), WIDE + 0.25, WIDE + 0.25, 0.25, 0.8)
    for a, b, radius, _ in limbs:
        shadow(dim, a, b, radius, radius, 1.6, 0.7)
    if ball is not None:
        at = (ball[0], ROUND, ball[1])
        shadow(dim, at, at, ROUND, ROUND, 0.5)
    canvas = BARE * (1 - 0.55 * dim * ON_TABLE)[..., None]
    depth = REACH.copy()
    if ball is not None:
        trace_limb(canvas, depth, at, at, ROUND, BALL, 0.3)
    for x, z, base in cups:
        trace_cup(canvas, depth, x, z, base)
    for a, b, radius, color in limbs:
        trace_limb(canvas, depth, a, b, radius, color)
    image = Image.fromarray(canvas.clip(0, 255).astype(np.uint8))
    return np.asarray(image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS))
