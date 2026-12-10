"""Project the tracked cast into a movable portrait camera on a 2D stage."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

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


def project(dancer, frame, camera, mirrored):
    start, end = CUTS[dancer : dancer + 2]
    sample = start + (frame - start) % (end - start)
    studio = reference_camera(dancer, mirrored)
    world = (poses()[sample] - 0.5) / studio[2] + studio[:2]
    return (world - camera[:2]) * camera[2] + 0.5


def draw_dancer(draw, points, costume):
    shirt, pants, hair, skin = costume
    p = [(round(x * WIDTH), round(y * HEIGHT)) for x, y in points]
    nose, ls, rs, le, re, lw, rw, lh, rh, lk, rk, la, ra = p
    torso = max(12, ((lh[1] - ls[1]) + (rh[1] - rs[1])) / 2)

    def dot(center, radius, color):
        x, y = center
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)

    def limb(a, b, width, color):
        width = max(2, round(torso * width))
        draw.line((a, b), fill=color, width=width)
        dot(a, width // 2, color)
        dot(b, width // 2, color)

    for hip, knee, ankle in ((lh, lk, la), (rh, rk, ra)):
        limb(hip, knee, 0.29, pants)
        limb(knee, ankle, 0.21, pants)
        limb(ankle, (ankle[0] - 3, ankle[1] + 2), 0.18, "#eee8db")
    draw.polygon([ls, rs, rh, lh], fill=shirt)
    limb(lh, rh, 0.21, shirt)
    for shoulder, elbow, wrist in ((ls, le, lw), (rs, re, rw)):
        limb(shoulder, elbow, 0.23, shirt)
        limb(elbow, wrist, 0.16, shirt)
        dot(wrist, max(2, round(torso * 0.085)), skin)
    radius = max(5, round(torso * 0.235))
    dot((nose[0], nose[1] - radius // 3), radius + 2, hair)
    dot(nose, radius - 1, skin)
    draw.pieslice(
        (
            nose[0] - radius,
            nose[1] - radius - 3,
            nose[0] + radius,
            nose[1] + radius - 3,
        ),
        180,
        337,
        fill=hair,
    )


def render_camera(frame, camera, mirrored=False):
    pan, tilt, zoom = camera
    image = Image.new("RGB", (WIDTH, HEIGHT), "#d4ccbc")
    d = ImageDraw.Draw(image)
    floor = int((0.5 + (0.26 - tilt) * zoom) * HEIGHT)
    d.rectangle((0, floor, WIDTH, max(HEIGHT, floor)), fill="#726e69")
    # The wall, windows and floor seams stay fixed in world space.
    for mark in range(-4, 17):
        x = int((0.5 + (mark * 0.52 - pan) * zoom) * WIDTH)
        width = int(0.41 * zoom * WIDTH)
        if x + width < 0 or x >= WIDTH:
            continue
        top = int((0.5 + (-0.50 - tilt) * zoom) * HEIGHT)
        bottom = int((0.5 + (-0.02 - tilt) * zoom) * HEIGHT)
        d.rectangle(
            (x, top, x + width, bottom), fill="#acbec0", outline="#66706e", width=2
        )
        d.line((x + width // 2, top, x + width // 2, bottom), fill="#e0e3d9", width=3)
        d.line((x, floor, x + (x - WIDTH // 2) // 2, HEIGHT), fill="#827d75")
    for dancer in range(SHOTS):
        points = project(dancer, frame, camera, mirrored)
        if points[:, 0].max() < -0.25 or points[:, 0].min() > 1.25:
            continue
        draw_dancer(d, points, WARDROBE[dancer])
    return image
