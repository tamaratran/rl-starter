"""Film six cuts of a real dance as the real camera did, while the dancers move about the room.

`Whim/Cameraman-v1` took every change in the lead dancer's place and size in the picture for
camera movement, and stood her on one spot. Here the real camera is measured from the office
behind her (`track.py`), and what is left over is the dancer walking towards or away from it.
"""

import json
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .moving import DIAGONAL, CameramanMoving, glide, moments, steady
from .scene import (
    CUTS,
    FINE,
    FLOOR,
    HEIGHT,
    MARKS,
    ROOT,
    SHOTS,
    STAGE,
    WALL,
    WARDROBE,
    WIDTH,
    Lens,
    cast_solid,
    office,
    poses,
    solids,
)

TORSO = 0.21  # of the frame height: a dancer on the stage line at zoom 1


@lru_cache(maxsize=1)
def background():
    return np.asarray(json.loads((ROOT / "background.json").read_text()))


@lru_cache(maxsize=12)
def real_path(shot, mirrored=False):
    """The real camera on every frame of a cut, and how far from it the lead dancer was.

    The camera's zoom follows the background's size, and its aim slides far enough to shift
    the wall behind the dancers as the background shifted. The
    dancer's size in the picture, over that zoom, is how near she stood: `STAGE` at the
    middle of the cut.
    """
    cut = slice(CUTS[shot], CUTS[shot + 1])
    track, moved = poses()[cut], background()[cut]
    shift, grown = steady(moved[:, :2]), steady(moved[:, 2])
    torso = steady(track[:, 7:9, 1].mean(axis=1) - track[:, 1:3, 1].mean(axis=1))
    zoom = grown / np.median(grown * TORSO / torso)
    depth = STAGE * zoom * TORSO / torso
    center = np.median(track[:, [1, 2, 7, 8]].mean(axis=1), axis=0)
    mark = 5 - MARKS[shot] if mirrored else MARKS[shot]
    start = np.array([mark, 0.0]) - (center - 0.5) / np.median(zoom)
    slid = -shift * WALL / (zoom[:, None] * STAGE)  # the wall is what was followed
    aim = start + slid - np.median(slid, axis=0)
    return np.column_stack([aim, zoom]), depth


def real_camera(shot, mirrored=False):
    return real_path(shot, mirrored)[0]


def stand(dancer, frame, mirrored):
    """A dancer's joints across the room, and how far from the lens they are."""
    start, end = CUTS[dancer : dancer + 2]
    sample = (frame - start) % (end - start)
    path, depth = real_path(dancer, mirrored)
    (x, y, zoom), away = path[sample], depth[sample]
    return [x, y] + (poses()[start + sample] - 0.5) * away / (zoom * STAGE), away


def filmed(points, away, camera):
    """Where joints that far from the lens fall in the camera's picture."""
    return (points - camera[:2]) * camera[2] * STAGE / away + 0.5


def view(frame, camera, mirrored=False):
    camera = np.asarray(camera)
    lens = Lens(camera)
    image = office(lens)
    seen = []
    for dancer in range(SHOTS):
        points, away = stand(dancer, frame, mirrored)
        flat = filmed(points, away, camera)
        if flat[:, 0].max() < -0.35 or flat[:, 0].min() > 1.35:
            continue
        parts, feet, t = solids(points, WARDROBE[dancer])
        step = np.array([0, 0, away - STAGE])
        parts = [(a + step, b + step, radius, color) for a, b, radius, color in parts]
        seen.append((away, parts, feet, t))
    shade = Image.new("L", image.size, 0)
    d = ImageDraw.Draw(shade)
    for away, _, feet, t in seen:  # soft shadows on the carpet
        for x, z, r in (
            (feet[0] + 0.25 * t, away + 0.3 * t, 0.75 * t),
            (feet[0], away, 0.5 * t),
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
    for _, parts, _, _ in seen:
        for a, b, radius, color in parts:
            cast_solid(lens, canvas, depth, a, b, radius, color)
    image = Image.fromarray(canvas.astype(np.uint8))
    return image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def differences(shot, keys, mirrored):
    """How far the recording is from the real video on each frame of a cut."""
    errors = []
    for frame, camera in zip(range(CUTS[shot], CUTS[shot + 1]), glide(shot, keys)):
        seen = filmed(*stand(shot, frame, mirrored), camera)
        gap = np.linalg.norm((seen - poses()[frame]) * DIAGONAL, axis=1)
        errors.append(float(gap.mean()))
    return errors


def closest(shot, mirrored=False):
    """The real camera at the moments a cut's camera is set: the best the settings allow."""
    return real_camera(shot, mirrored)[moments(shot) - CUTS[shot]]


class CameramanTracked(CameramanMoving):
    """`CameramanMoving`, graded against the measured camera, with dancers who move about."""

    differences = staticmethod(differences)
    view = staticmethod(view)


def replay(trace):
    env = CameramanTracked()
    frame, _ = env.reset(seed=trace["seed"], options={"case": trace["case"]})
    verdict = {"score": 0.0, "calls": 0}
    for action in trace["actions"]:
        frame, _, _, _, verdict = env.step(action)
    if env.shot < SHOTS:
        verdict = verdict | {"score": 0.0, "reason": "incomplete"}
    return frame, verdict
