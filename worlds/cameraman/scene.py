"""Film the tracked cast in a 3D office with a camera that slides, rises and zooms."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter

ROOT = Path(__file__).parent
WIDTH, HEIGHT = 192, 328
FPS = 8
CUTS = (0, 29, 53, 77, 104, 131, 155)
SHOTS = len(CUTS) - 1
# Stage marks and wardrobe follow performers, independent of who is filming.
MARKS = np.array([1.0, 3.0, 2.0, 0.0, 4.0, 5.0])
WARDROBE = [
    ("#ebe5d8", "#333139", "#805a3d", "#e3af91"),
    ("#ac815d", "#413f48", "#393031", "#b97d60"),
    ("#c53747", "#463e48", "#86583c", "#e7ae90"),
    ("#c8b19a", "#8a7567", "#514036", "#dbab91"),
    ("#485363", "#3c424c", "#75523e", "#e4b198"),
    ("#373a40", "#74757a", "#3c3029", "#b47c5d"),
]


@lru_cache(maxsize=1)
def poses():
    return np.asarray(json.loads((ROOT / "poses.json").read_text()))


@lru_cache(maxsize=1)
def reference_sheet():
    with Image.open(ROOT / "frames.jpg") as image:
        return image.convert("RGB")


def original(frame):
    x, y = (frame % 8) * WIDTH, (frame // 8) * HEIGHT
    return reference_sheet().crop((x, y, x + WIDTH, y + HEIGHT))


@lru_cache(maxsize=12)
def reference_camera(shot, mirrored=False):
    track = poses()[CUTS[shot] : CUTS[shot + 1]]
    center = np.median(track[:, [1, 2, 7, 8]].mean(axis=1), axis=0)
    torso = track[:, 7:9, 1].mean(axis=1) - track[:, 1:3, 1].mean(axis=1)
    zoom = float(np.median(torso) / 0.21)
    mark = 5 - MARKS[shot] if mirrored else MARKS[shot]
    center_world = np.array([mark, 0.0]) - (center - 0.5) / zoom
    return np.array([*center_world, zoom])


def stand(dancer, frame, mirrored):
    """Where a dancer's joints are on the stage, in frame widths and heights."""
    start, end = CUTS[dancer : dancer + 2]
    sample = start + (frame - start) % (end - start)
    studio = reference_camera(dancer, mirrored)
    return (poses()[sample] - 0.5) / studio[2] + studio[:2]


def project(dancer, frame, camera, mirrored):
    return (stand(dancer, frame, mirrored) - camera[:2]) * camera[2] + 0.5


# The room, in pixels of an unzoomed frame: x to the right, y down, z away from the lens.
FINE = 3  # drawn this many times larger, then shrunk, for smooth edges
STAGE = 600.0  # the dancers' line, where zoom 1 shows one frame width
WALL = 860.0
FLOOR = 0.43 * HEIGHT
CEILING = FLOOR - 400.0
NEAR = 90.0
SUN = np.array([-0.45, -0.7, -0.55]) / np.linalg.norm([-0.45, -0.7, -0.55])


def rgb(color):
    return np.array(ImageColor.getrgb(color), float)


def tint(color, k):
    return tuple(int(v) for v in np.clip(rgb(color) * k, 0, 255))


class Lens:
    """A camera on a slider: pan and tilt move it, zoom lengthens the lens."""

    def __init__(self, camera):
        pan, tilt, zoom = camera
        self.at = np.array([pan * WIDTH, tilt * HEIGHT, 0.0])
        self.focal = zoom * STAGE * FINE
        self.middle = np.array([WIDTH, HEIGHT]) * FINE / 2

    def see(self, point):
        x, y, z = np.asarray(point, float) - self.at
        return tuple(self.middle + self.focal * np.array([x, y]) / z)

    def face(self, draw, corners, fill, outline=None):
        corners = np.asarray(corners, float)
        kept = []
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):  # clip at the lens
            if a[2] >= NEAR:
                kept.append(a)
            if (a[2] >= NEAR) != (b[2] >= NEAR):
                kept.append(a + (b - a) * (NEAR - a[2]) / (b[2] - a[2]))
        if len(kept) >= 3:
            draw.polygon([self.see(p) for p in kept], fill=fill, outline=outline)

    def box(self, draw, low, high, color):
        """A cupboard-like block against the wall: the faces a lens in front can see."""
        (x0, y0, z0), (x1, y1, z1) = low, high
        if self.at[0] < x0:
            side = [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)]
            self.face(draw, side, tint(color, 0.72))
        if self.at[0] > x1:
            side = [(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)]
            self.face(draw, side, tint(color, 0.6))
        if self.at[1] < y0:
            top = [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)]
            self.face(draw, top, tint(color, 1.12))
        front = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)]
        self.face(draw, front, tint(color, 0.9))


def office(lens):
    """Ceiling, window wall, furniture and floor, all behind or under the dancers."""
    size = (WIDTH * FINE, HEIGHT * FINE)
    image = Image.new("RGB", size, "#cfc7b8")
    d = ImageDraw.Draw(image)
    left = lens.at[0] - 1500
    right = lens.at[0] + 1500
    d.rectangle((0, 0, *size), fill="#d9d2c4")
    lens.face(
        d,
        [
            (left, CEILING, NEAR),
            (right, CEILING, NEAR),
            (right, CEILING, WALL),
            (left, CEILING, WALL),
        ],
        "#ece8df",
    )
    for row in (300.0, 560.0, 800.0):  # strip lights
        for k in range(int(left // 260), int(right // 260) + 1):
            x = k * 260.0 + 60
            lens.face(
                d,
                [
                    (x, CEILING, row),
                    (x + 140, CEILING, row),
                    (x + 140, CEILING, row + 26),
                    (x, CEILING, row + 26),
                ],
                "#fffdf4",
            )
    lens.face(
        d,
        [
            (left, FLOOR, NEAR),
            (right, FLOOR, NEAR),
            (right, FLOOR, WALL),
            (left, FLOOR, WALL),
        ],
        "#77726b",
    )
    for k in range(int(left // 96), int(right // 96) + 1):  # carpet tiles
        d.line(
            [lens.see((k * 96.0, FLOOR, NEAR)), lens.see((k * 96.0, FLOOR, WALL))],
            fill="#68635d",
            width=FINE,
        )
    for z in np.arange(120.0, WALL, 96.0):
        d.line(
            [lens.see((left, FLOOR, z)), lens.see((right, FLOOR, z))],
            fill="#68635d",
            width=FINE,
        )
    for mark in range(SHOTS):  # tape crosses where the cast stand
        x = mark * WIDTH
        for a, b in (((-9, -9), (9, 9)), ((-9, 9), (9, -9))):
            d.line(
                [
                    lens.see((x + a[0], FLOOR, STAGE + 14 + a[1])),
                    lens.see((x + b[0], FLOOR, STAGE + 14 + b[1])),
                ],
                fill="#e9e2c8",
                width=2 * FINE,
            )
    for k in range(
        int(left // 250), int(right // 250) + 1
    ):  # windows in a slatted wall
        x = k * 250.0
        for slat in np.arange(x + 172, x + 250, 13.0):
            d.line(
                [lens.see((slat, CEILING, WALL)), lens.see((slat, FLOOR, WALL))],
                fill="#b9a88e",
                width=FINE,
            )
        top, sill = CEILING + 60, FLOOR - 120
        lens.face(
            d,
            [
                (x, top, WALL),
                (x + 160, top, WALL),
                (x + 160, sill, WALL),
                (x, sill, WALL),
            ],
            "#a9c1c9",
            "#5f6866",
        )
        lens.face(
            d,
            [
                (x, top, WALL),
                (x + 160, top, WALL),
                (x + 160, top + 90, WALL),
                (x, top + 90, WALL),
            ],
            "#c4d8de",
        )
        d.line(
            [lens.see((x + 80, top, WALL)), lens.see((x + 80, sill, WALL))],
            fill="#eef0e8",
            width=2 * FINE,
        )
        d.line(
            [lens.see((x, sill, WALL)), lens.see((x + 160, sill, WALL))],
            fill="#eef0e8",
            width=3 * FINE,
        )
    d.line(
        [lens.see((left, FLOOR, WALL)), lens.see((right, FLOOR, WALL))],
        fill="#efe9dc",
        width=4 * FINE,
    )
    for k in range(
        int(left // 500) - 1, int(right // 500) + 2
    ):  # a desk, a cabinet, a plant
        x = k * 500.0
        lens.box(
            d,
            (x + 20, FLOOR - 108, WALL - 90),
            (x + 150, FLOOR - 100, WALL - 10),
            "#b58a5c",
        )
        lens.box(
            d, (x + 26, FLOOR - 100, WALL - 84), (x + 34, FLOOR, WALL - 76), "#4a4a4e"
        )
        lens.box(
            d, (x + 136, FLOOR - 100, WALL - 84), (x + 144, FLOOR, WALL - 76), "#4a4a4e"
        )
        lens.box(
            d,
            (x + 62, FLOOR - 150, WALL - 40),
            (x + 112, FLOOR - 112, WALL - 34),
            "#26282d",
        )
        lens.box(
            d, (x + 260, FLOOR - 170, WALL - 60), (x + 330, FLOOR, WALL - 4), "#8d949a"
        )
        lens.box(
            d, (x + 400, FLOOR - 46, WALL - 70), (x + 436, FLOOR, WALL - 34), "#c9b9a3"
        )
        px, py = lens.see((x + 418, FLOOR - 96, WALL - 52))
        r = 44 * lens.focal / (WALL - 52)
        d.ellipse((px - r, py - r * 1.2, px + r, py + r * 1.2), fill="#4f7350")
        d.ellipse(
            (px - r * 0.7, py - r * 1.1, px + r * 0.3, py + r * 0.2), fill="#638a5f"
        )
    return image


def solids(points, costume):
    """A dancer as round limbs: (end, end, radius, colour) in room pixels."""
    shirt, pants, hair, skin = costume
    p = np.column_stack([points * (WIDTH, HEIGHT), np.full(len(points), STAGE)])
    nose, ls, rs, le, re, lw, rw, lh, rh, lk, rk, la, ra = p
    neck, hips = (ls + rs) / 2, (lh + rh) / 2
    t = max(30.0, float(hips[1] - neck[1]))
    parts = []
    for hip, knee, ankle in ((lh, lk, la), (rh, rk, ra)):
        parts += [(hip, knee, 0.15 * t, pants), (knee, ankle, 0.105 * t, pants)]
        toe = ankle + (0.1 * t * np.sign(ankle[0] - hips[0] or 1), 0.09 * t, -0.3 * t)
        parts.append((ankle + (0, 0.07 * t, 0), toe, 0.085 * t, "#eee8db"))
    parts += [(ls, rs, 0.14 * t, shirt), (lh, rh, 0.17 * t, shirt)]
    parts.append((neck + (0, 0.16 * t, 0), hips - (0, 0.1 * t, 0), 0.3 * t, shirt))
    for shoulder, elbow, wrist in ((ls, le, lw), (rs, re, rw)):
        parts += [(shoulder, elbow, 0.115 * t, shirt), (elbow, wrist, 0.085 * t, shirt)]
        parts.append((wrist, wrist, 0.09 * t, skin))
    head = 0.24 * t
    parts.append((neck, nose, 0.08 * t, skin))
    parts.append((nose, nose, head, skin))
    crown = nose + (0, -0.22 * head, 0.3 * head)
    parts.append((crown, crown, 1.04 * head, hair))
    return parts, (la + ra) / 2, t


def cast_solid(lens, canvas, depth, a, b, radius, color):
    """Ray-trace one round limb into the picture where it is nearest the lens."""
    height, width = depth.shape
    ends = np.array([lens.see(a), lens.see(b)])
    reach = radius * lens.focal / (min(a[2], b[2]) - radius) + 2
    x0, y0 = np.floor(ends.min(axis=0) - reach).astype(int)
    x1, y1 = np.ceil(ends.max(axis=0) + reach).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, width), min(y1, height)
    if x0 >= x1 or y0 >= y1:
        return
    xs, ys = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    way = np.stack(
        [
            (xs - lens.middle[0]) / lens.focal,
            (ys - lens.middle[1]) / lens.focal,
            np.ones_like(xs),
        ],
        -1,
    )
    way /= np.linalg.norm(way, axis=-1, keepdims=True)
    ba, oa = b - a, lens.at - a
    baba, baoa = ba @ ba, ba @ oa
    bard, rdoa = way @ ba, way @ oa
    far = np.full(xs.shape, np.inf)

    def ball(off):
        along = way @ off
        inside = along**2 - (off @ off - radius**2)
        with np.errstate(invalid="ignore"):
            return np.where(inside > 0, -along - np.sqrt(np.abs(inside)), np.inf)

    reachs = far
    if baba > 1e-9:
        A = baba - bard**2
        B = baba * rdoa - baoa * bard
        C = baba * (oa @ oa) - baoa**2 - radius**2 * baba
        h = B * B - A * C
        with np.errstate(invalid="ignore", divide="ignore"):
            t = (-B - np.sqrt(np.abs(h))) / A
        along = baoa + t * bard
        reachs = np.where((h >= 0) & (along > 0) & (along < baba), t, np.inf)
        reachs = np.minimum(reachs, ball(lens.at - b))
    reachs = np.minimum(reachs, ball(oa))
    hit = reachs < depth[y0:y1, x0:x1]
    if not hit.any():
        return
    spot = lens.at + way[hit] * reachs[hit, None]
    pa = spot - a
    along = np.clip(pa @ ba / baba, 0, 1) if baba > 1e-9 else np.zeros(len(pa))
    normal = (pa - along[:, None] * ba) / radius
    glow = 0.5 + 0.62 * np.clip(normal @ SUN, 0, 1) + 0.1 * np.clip(-normal[:, 1], 0, 1)
    shine = 0.16 * np.clip(normal @ SUN, 0, 1) ** 12
    canvas[y0:y1, x0:x1][hit] = np.clip(
        rgb(color) * glow[:, None] + 255 * shine[:, None], 0, 255
    )
    depth[y0:y1, x0:x1][hit] = reachs[hit]


def render_camera(frame, camera, mirrored=False, stand=stand):
    lens = Lens(camera)
    image = office(lens)
    seen = []
    for dancer in range(SHOTS):
        points = stand(dancer, frame, mirrored)
        flat = (points - np.asarray(camera)[:2]) * camera[2] + 0.5
        if flat[:, 0].max() < -0.35 or flat[:, 0].min() > 1.35:
            continue
        seen.append(solids(points, WARDROBE[dancer]))
    shade = Image.new("L", image.size, 0)
    d = ImageDraw.Draw(shade)
    for parts, feet, t in seen:  # soft shadows on the carpet
        for x, z, r in (
            (feet[0] + 0.25 * t, STAGE + 0.3 * t, 0.75 * t),
            (feet[0], STAGE, 0.5 * t),
        ):
            ring = [
                lens.see((x + r * np.cos(k), FLOOR, z + 0.6 * r * np.sin(k)))
                for k in np.linspace(0, 2 * np.pi, 24, endpoint=False)
            ]
            d.polygon(ring, fill=70)
    shade = shade.filter(ImageFilter.GaussianBlur(4 * FINE))
    image = Image.composite(Image.new("RGB", image.size, "#2a2724"), image, shade)
    canvas = np.asarray(image, float).copy()
    depth = np.full(canvas.shape[:2], np.inf)
    for parts, _, _ in seen:
        for a, b, radius, color in parts:
            cast_solid(
                lens,
                canvas,
                depth,
                np.asarray(a, float),
                np.asarray(b, float),
                radius,
                color,
            )
    image = Image.fromarray(canvas.astype(np.uint8))
    return image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
