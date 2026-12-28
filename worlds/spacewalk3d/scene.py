"""Draw the station, the Earth and the tether as seen from inside the helmet."""

import math
from functools import cache
from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw

from worlds.fonts import sans

WIDTH, HEIGHT = 960, 640
FOCAL, CLOSE = 440.0, 0.15
LIGHT = np.array((0.45, 0.3, 0.84))
EARTH = math.cos(math.radians(66))

TRUSS, WHITE, ARRAY, FIN = "#b9bcc2", "#e4e3de", "#27408f", "#d6d2c4"
BOXES = (
    ((-16, -0.6, -0.6), (16, 0.6, 0.6), TRUSS),
    ((-2, 0.6, -1.5), (2, 7, 1.5), WHITE),
    ((-2, -7, -1.5), (2, -0.6, 1.5), WHITE),
    ((10, 1, -0.05), (15, 6.5, 0.05), ARRAY),
    ((10, -6.5, -0.05), (15, -1, 0.05), ARRAY),
    ((-15, 1, -0.05), (-10, 6.5, 0.05), ARRAY),
    ((-15, -6.5, -0.05), (-10, -1, 0.05), ARRAY),
    ((4.5, -0.1, 0.6), (6.5, 0.1, 5), FIN),
    ((-6.5, -0.1, 0.6), (-4.5, 0.1, 5), FIN),
)
AIRLOCK = ((0.0, 7.0, 0.0), (0.0, 1.0, 0.0))
SITES = (
    ((-13.0, 0.0, 0.6), (0.0, 0.0, 1.0)),
    ((-8.0, 0.0, 0.6), (0.0, 0.0, 1.0)),
    ((8.0, 0.0, 0.6), (0.0, 0.0, 1.0)),
    ((13.0, 0.0, 0.6), (0.0, 0.0, 1.0)),
    ((0.0, -4.0, 1.5), (0.0, 0.0, 1.0)),
    ((0.0, -7.0, 0.0), (0.0, -1.0, 0.0)),
    ((12.5, -3.5, 0.05), (0.0, 0.0, 1.0)),
    ((-12.5, 3.5, 0.05), (0.0, 0.0, 1.0)),
)
# Twice the truss, two more modules, four more arrays and radiators: sixteen panels.
LARGE_BOXES = (
    ((-32, -0.6, -0.6), (32, 0.6, 0.6), TRUSS),
    *BOXES[1:],
    ((18, 0.6, -1.5), (22, 7, 1.5), WHITE),
    ((-22, -7, -1.5), (-18, -0.6, 1.5), WHITE),
    ((26, 1, -0.05), (31, 6.5, 0.05), ARRAY),
    ((26, -6.5, -0.05), (31, -1, 0.05), ARRAY),
    ((-31, 1, -0.05), (-26, 6.5, 0.05), ARRAY),
    ((-31, -6.5, -0.05), (-26, -1, 0.05), ARRAY),
    ((23, -0.1, 0.6), (25, 0.1, 5), FIN),
    ((-25, -0.1, 0.6), (-23, 0.1, 5), FIN),
)
LARGE_SITES = (
    *SITES,
    ((-29.0, 0.0, 0.6), (0.0, 0.0, 1.0)),
    ((29.0, 0.0, 0.6), (0.0, 0.0, 1.0)),
    ((20.0, 4.0, 1.5), (0.0, 0.0, 1.0)),
    ((-20.0, -4.0, 1.5), (0.0, 0.0, 1.0)),
    ((20.0, 7.0, 0.0), (0.0, 1.0, 0.0)),
    ((-20.0, -7.0, 0.0), (0.0, -1.0, 0.0)),
    ((28.5, 3.5, 0.05), (0.0, 0.0, 1.0)),
    ((-28.5, -3.5, 0.05), (0.0, 0.0, 1.0)),
)
STATIONS = {"small": (BOXES, SITES), "large": (LARGE_BOXES, LARGE_SITES)}


def shade(color, k, tint=(0, 0, 0)):
    parts = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return tuple(max(0, min(255, round(c * k + t))) for c, t in zip(parts, tint))


def axes(yaw, pitch):
    """The astronaut's forward, right and up as directions in space."""
    ahead = np.array(
        (
            math.cos(pitch) * math.cos(yaw),
            math.cos(pitch) * math.sin(yaw),
            math.sin(pitch),
        )
    )
    right = np.array((math.sin(yaw), -math.cos(yaw), 0.0))
    return ahead, right, np.cross(right, ahead)


@cache
def tiles(station="small"):
    """Every face of the station cut into small squares: (corners, normal, colour)."""
    out = []
    for low, high, color in STATIONS[station][0]:
        low, high = np.array(low, dtype=float), np.array(high, dtype=float)
        for axis in range(3):
            a, b = [k for k in range(3) if k != axis]
            na = max(1, math.ceil((high[a] - low[a]) / 2.5))
            nb = max(1, math.ceil((high[b] - low[b]) / 2.5))
            for side, sign in ((low, -1.0), (high, 1.0)):
                normal = np.zeros(3)
                normal[axis] = sign
                for i in range(na):
                    for j in range(nb):
                        corners = []
                        for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                            p = np.zeros(3)
                            p[axis] = side[axis]
                            p[a] = low[a] + (high[a] - low[a]) * (i + di) / na
                            p[b] = low[b] + (high[b] - low[b]) * (j + dj) / nb
                            corners.append(p)
                        tone = (
                            color
                            if (i + j) % 2
                            else "#{:02x}{:02x}{:02x}".format(*shade(color, 0.94))
                        )
                        out.append((np.array(corners), normal, tone))
    return out


def plate(point, out, size):
    """A square lying on the station's skin at a point, facing out."""
    point, out = np.array(point, dtype=float), np.array(out, dtype=float)
    a = np.array((1.0, 0.0, 0.0)) if abs(out[0]) < 0.5 else np.array((0.0, 1.0, 0.0))
    b = np.cross(out, a)
    base = point + 0.04 * out
    return np.array(
        [base + size * (i * a + j * b) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    )


def hidden(eye, point, boxes=BOXES):
    """Whether any part of the station lies on the straight line from the eye to a point."""
    way = point - eye
    for low, high, _ in boxes:
        start, end = 0.0, 1.0
        for k in range(3):
            if abs(way[k]) < 1e-12:
                if not low[k] <= eye[k] <= high[k]:
                    start, end = 1.0, 0.0
                continue
            a, b = sorted(((low[k] - eye[k]) / way[k], (high[k] - eye[k]) / way[k]))
            start, end = max(start, a), min(end, b)
        if start < end:
            return True
    return False


@cache
def stars():
    rng = np.random.default_rng(7)
    spots = rng.normal(size=(500, 3))
    return spots / np.hypot.reduce(spots, axis=1)[:, None], rng.uniform(120, 255, 500)


def sky(ahead, right, up):
    """Black space and the Earth below, drawn small and stretched to the picture."""
    w, h = WIDTH // 4, HEIGHT // 4
    xs = (np.arange(w) * 4 + 2 - WIDTH / 2) / FOCAL
    ys = (HEIGHT / 2 - np.arange(h) * 4 - 2) / FOCAL
    rays = ahead[None, None] + xs[None, :, None] * right + ys[:, None, None] * up
    rays /= np.hypot.reduce(rays, axis=2)[..., None]
    down = -rays[..., 2]
    cloud = np.sin(rays[..., 0] * 9 + np.sin(rays[..., 1] * 7) * 2) * np.sin(
        rays[..., 1] * 11
    )
    land = np.sin(rays[..., 0] * 3.1 + 1) * np.sin(rays[..., 1] * 2.3 + 2) > 0.45
    ground = np.where(land[..., None], (58, 98, 62), (24, 70, 140)).astype(float)
    ground += np.clip(cloud, 0, 1)[..., None] * 150
    ground *= np.clip((down - EARTH) * 6 + 0.55, 0.3, 1)[..., None]
    glow = np.clip(1 - np.abs(down - EARTH) * 28, 0, 1)[..., None] * np.array(
        (90, 150, 255)
    )
    image = np.where((down > EARTH)[..., None], ground, 4.0) + glow
    return Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).resize(
        (WIDTH, HEIGHT), Image.BILINEAR
    )


def clip(points):
    """Cut a polygon in camera space to what lies in front of the visor."""
    out = []
    for k, here in enumerate(points):
        prev = points[k - 1]
        if (prev[2] >= CLOSE) != (here[2] >= CLOSE):
            t = (CLOSE - prev[2]) / (here[2] - prev[2])
            out.append(prev + t * (here - prev))
        if here[2] >= CLOSE:
            out.append(here)
    return out


def flat(points):
    return [
        (WIDTH / 2 + FOCAL * p[0] / p[2], HEIGHT / 2 - FOCAL * p[1] / p[2])
        for p in points
    ]


@cache
def visor():
    """The helmet rim around the view."""
    rim = Image.new("RGBA", (WIDTH, HEIGHT), (14, 15, 18, 255))
    d = ImageDraw.Draw(rim)
    d.rounded_rectangle((26, 20, WIDTH - 26, HEIGHT - 20), 150, fill=(60, 64, 70, 255))
    d.rounded_rectangle((38, 30, WIDTH - 38, HEIGHT - 30), 140, fill=(0, 0, 0, 0))
    return rim


def draw(state):
    from worlds import walkthrough

    if walkthrough.enabled:
        from . import walk

        return walk.draw(state)
    at = np.asarray(state["at"], dtype=float)
    ahead, right, up = axes(state["yaw"], state["pitch"])
    turn = np.array((right, up, ahead))
    image = sky(ahead, right, up)
    d = ImageDraw.Draw(image)
    spots, glints = stars()
    seen = spots @ turn.T
    for (x, y, z), glint in zip(seen, glints):
        if z > 0.2:
            px, py = WIDTH / 2 + FOCAL * x / z, HEIGHT / 2 - FOCAL * y / z
            ray = (ahead * z + right * x + up * y)[2]
            if -ray < EARTH and 0 <= px < WIDTH and 0 <= py < HEIGHT:
                d.point((px, py), fill=(int(glint),) * 3)
    faces, plates = [], []
    boxes, sites = STATIONS[state.get("station", "small")]
    # A walk with one fault names it in `site`; a walk with several lists those still broken.
    broken = state.get("faults", () if state["repaired"] else (state["site"],))
    for corners, normal, color in tiles(state.get("station", "small")):
        if normal @ (corners[0] - at) >= 0:
            continue
        lit = 0.3 + 0.7 * max(0.0, float(normal @ LIGHT))
        tint = (0, 8, 22) if normal[2] < 0 else (0, 0, 0)
        far = float(np.hypot.reduce(corners.mean(axis=0) - at))
        faces.append((far, corners, shade(color, lit, tint), None))
    marks = [(AIRLOCK, "airlock")]
    marks += [
        (site, "fault" if k in broken else "panel") for k, site in enumerate(sites)
    ]
    for (point, out), kind in marks:
        if np.array(out) @ (np.array(point) - at) >= 0:
            continue
        if not hidden(at, np.array(point) + 0.1 * np.array(out), boxes):
            size = 0.9 if kind == "airlock" else 0.55
            plates.append((plate(point, out, size), None, kind))
    ordered = [face[1:] for face in sorted(faces, key=lambda face: -face[0])]
    for corners, color, kind in ordered + plates:
        shape = clip(list((corners - at) @ turn.T))
        if len(shape) < 3:
            continue
        spot = flat(shape)
        if kind is None:
            d.polygon(spot, fill=color)
        elif kind == "airlock":
            d.polygon(spot, fill=(40, 46, 52), outline=(70, 230, 120), width=4)
            cx = sum(p[0] for p in spot) / len(spot)
            cy = sum(p[1] for p in spot) / len(spot)
            r = max(2.0, 0.3 * math.dist(spot[0], spot[2]) / 1.42)
            d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(70, 230, 120), width=3)
        elif kind == "fault":
            d.polygon(spot, fill=(255, 176, 0), outline=(30, 24, 8), width=3)
            d.line([spot[0], spot[2 % len(spot)]], fill=(30, 24, 8), width=3)
            d.line([spot[1], spot[3 % len(spot)]], fill=(30, 24, 8), width=3)
        else:
            d.polygon(spot, fill=(118, 132, 150), outline=(70, 80, 94), width=2)
    hip = at - 0.45 * up + 0.25 * ahead + 0.2 * right
    anchor = np.array(AIRLOCK[0])
    rope = [hip + (anchor - hip) * k / 24 for k in range(25)]
    for a, b in pairwise(rope):
        part = clip([(a - at) @ turn.T, (b - at) @ turn.T])
        if len(part) == 2:
            d.line(
                flat(part), fill=(236, 226, 190), width=max(1, round(5 / part[0][2]))
            )
    return display(image, state)


def display(image, state):
    d = ImageDraw.Draw(image)
    image.paste(visor(), (0, 0), visor())
    used, length = state["tether"]
    words = (
        f"O2 {round(state['oxygen'] * 100)}%",
        f"TETHER {used:.0f} of {length:.0f} m",
        f"SPEED {state['speed']:.2f} m/s",
        state.get("notice")
        or ("PANEL REPAIRED" if state["repaired"] else "PANEL FAULT"),
    )
    for k, word in enumerate(words):
        low = state["oxygen"] < 0.2 and k == 0
        d.text(
            (210 + k * 180, HEIGHT - 56),
            word,
            font=sans(15, True),
            fill=(255, 120, 90) if low else (150, 235, 190),
            anchor="mm",
        )
    return image
