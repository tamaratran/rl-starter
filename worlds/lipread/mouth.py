"""Open a photographed animal's mouth: the jaw drops, the lips part, and the inside shows."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 400  # a frame of the clip, pixels square
# Each animal: the closed mouth traced left to right, where the chin ends under it, how far
# the jaw can drop, which front teeth it has, and the square of the photo the clip shows.
ANIMALS = {
    "cow": {
        "line": ((545, 597), (565, 604), (600, 605), (638, 604), (662, 597)),
        "chin": 672,
        "drop": 60,
        "teeth": (False, True),
        "crop": (600, 470, 440),
        "light": 0.75,
    },
    "alpaca": {
        "line": ((463, 391), (482, 398), (508, 397), (533, 399), (556, 395)),
        "chin": 452,
        "drop": 44,
        "teeth": (False, True),
        "crop": (520, 330, 330),
        "light": 0.9,
    },
    "goat": {
        "line": ((430, 722), (455, 740), (481, 749), (506, 746), (530, 731)),
        "chin": 792,
        "drop": 44,
        "teeth": (False, True),
        "crop": (480, 640, 440),
        "light": 0.95,
    },
    "cat": {
        "line": ((437, 531), (453, 541), (470, 537), (487, 542), (503, 532)),
        "chin": 590,
        "drop": 34,
        "teeth": (True, True),
        "crop": (470, 440, 340),
        "light": 1.0,
    },
}
REST = {
    "open": 0.0,
    "round": 0.0,
    "lift": 0.0,
    "tongue": 0.0,
    "bite": 0.0,
    "slide": 0.0,
}
CAVITY, TONGUE, TOOTH = (38, 12, 16), (196, 104, 112), (232, 222, 196)


@lru_cache
def photo(animal):
    path = Path(__file__).with_name("animals") / f"{animal}.jpg"
    return np.asarray(Image.open(path).convert("RGB"), np.float32)


def sample(picture, x, y):
    """The picture's colour at fractional places, blended from the four pixels around each."""
    high, wide = picture.shape[:2]
    x, y = np.clip(x, 0, wide - 1.001), np.clip(y, 0, high - 1.001)
    left, top = x.astype(int), y.astype(int)
    fx, fy = (x - left)[..., None], (y - top)[..., None]
    upper = picture[top, left] * (1 - fx) + picture[top, left + 1] * fx
    lower = picture[top + 1, left] * (1 - fx) + picture[top + 1, left + 1] * fx
    return upper * (1 - fy) + lower * fy


def ease(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def speak(animal, shape):
    """The whole photo with the mouth in one shape.

    ``open`` drops the jaw, ``round`` purses the lips (negative spreads them), ``lift`` bares
    the upper lip, ``tongue`` raises the tongue, ``bite`` brings the teeth together and ``slide`` grinds the jaw sideways.
    """
    spec, picture = ANIMALS[animal], photo(animal)
    shape = REST | shape
    line = np.array(spec["line"], np.float32)
    middle, half = (line[0, 0] + line[-1, 0]) / 2, (line[-1, 0] - line[0, 0]) / 2
    drop, floor = spec["drop"], spec["chin"]
    level = float(line[:, 1].mean())
    reach = 1.9 * half
    x0, x1 = int(middle - reach), int(middle + reach)
    y0 = int(level - 1.4 * half)
    y1 = min(int(floor + 2.2 * drop), picture.shape[0] - 1)
    xs, ys = np.meshgrid(
        np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32)
    )
    # Pursing draws the lips in toward the middle; spreading pulls them out.
    near = np.exp(-(((xs - middle) / (1.15 * half)) ** 2) - ((ys - level) / half) ** 2)
    xs = middle + (xs - middle) * (1 + 0.42 * shape["round"] * near)
    across = (xs - middle) / half
    lips = np.interp(xs, line[:, 0], line[:, 1])
    narrow = 0.75 + 1.6 * max(shape["round"], 0)
    span = np.clip(1 - np.abs(across) ** 2, 0, 1)
    gape = shape["open"] * drop * span**narrow
    above = 0.3 * shape["lift"] * drop * span**0.6 + 0.12 * gape
    below = 0.88 * gape + 0.06 * shape["lift"] * drop * span
    t = ys - lips
    # The lip above lifts and the skin over it bunches up within a short way.
    up = t.copy()
    for _ in range(3):
        up = t + above * ease(1 + up / (0.9 * half)) * (up < 0)
    # The jaw below moves as a piece down to the chin, and what is under it gives way.
    depth = np.maximum(floor - lips, 1.5 * drop)
    down = t.copy()
    for _ in range(4):
        down = t - below * ease(1.7 - 0.9 * np.clip(down, 0, None) / depth)
    source = np.where(t < 0, up, down)
    # Chewing grinds the jaw sideways under the lip.
    carried = ease(1.7 - 0.9 * np.clip(down, 0, None) / depth) * ease(t / 3)
    aside = shape["slide"] * 0.22 * half * carried * ease(1.6 - np.abs(across))
    moved = sample(picture, xs - aside, lips + source)
    # Inside the mouth: a dark cavity, the tongue, and whatever front teeth the animal has.
    gap = above + below
    inside = np.clip((t + above) / np.maximum(gap, 1e-3), 0, 1)
    light = spec["light"]
    cavity = np.array(CAVITY, np.float32) * (0.7 + 0.9 * inside[..., None]) * light
    tall = (0.25 + 0.6 * shape["tongue"]) * gap
    tip = 1 - (across / (0.62 + 0.1 * shape["tongue"])) ** 2
    lick = ease((tall * np.clip(tip, 0, 1) ** 0.5 - (below - t)) / 2.0 + 0.5) * (
        tip > 0
    )
    sheen = 0.78 + 0.3 * np.clip(tip, 0, 1) - 0.25 * np.clip(t / (drop * 0.8), 0, 1)
    inner = cavity + (np.array(TONGUE) * sheen[..., None] * light - cavity) * lick[
        ..., None
    ] * min(1, gap.max() / 5)
    upper, lower = spec["teeth"]
    size = 0.2 * drop
    ridge = 0.72 + 0.28 * np.abs(np.sin(across * np.pi * 4.5)) ** 0.35
    tooth = np.array(TOOTH, np.float32) * light * ridge[..., None]
    wide = np.abs(across) < 0.6
    if lower:
        show = (
            size
            * (0.75 + 2.2 * shape["bite"])
            * np.clip(1 - (across / 0.6) ** 2, 0, 1) ** 0.4
        )
        seen = ease((show - (below - t)) / 1.5 + 0.5) * wide
        inner = inner + (tooth - inner) * seen[..., None]
    if upper:
        show = (
            size
            * (0.6 + 2.2 * shape["bite"] + shape["lift"])
            * np.clip(1 - (across / 0.6) ** 2, 0, 1) ** 0.4
        )
        seen = ease((show - (t + above)) / 1.5 + 0.5) * wide
        inner = inner + (tooth * 0.95 - inner) * seen[..., None]
    # The lips throw a soft shadow into the mouth and have a darker rim.
    shade = 0.55 + 0.45 * ease(np.minimum(t + above, below - t) / 4 + 0.2)
    inner = inner * shade[..., None]
    edge = np.minimum(t + above, below - t)
    open_here = ease(edge + 0.5) * ease(gap / 1.5)
    rim = 1 - 0.3 * ease(1 - np.abs(edge) / 3) * ease(gap / 3)
    mixed = (
        moved * rim[..., None] * (1 - open_here[..., None])
        + inner * open_here[..., None]
    )
    # Fade the patch into the untouched photo around it.
    fade = ease((reach - np.abs(xs - middle)) / (0.3 * half))
    fade = fade * ease((ys - y0) / (0.3 * half)) * ease((y1 - ys) / (0.6 * drop))
    out = picture.copy()
    out[y0:y1, x0:x1] = (
        picture[y0:y1, x0:x1] * (1 - fade[..., None]) + mixed * fade[..., None]
    )
    return out


def frame(animal, shape, pose=(0.0, 0.0, 0.0, 1.0), gain=1.0, grain=None):
    """One frame of the clip: the photo with its mouth in ``shape``, as the phone held it.

    ``pose`` is the camera's shift right and down in pixels, its roll and its zoom.
    """
    picture = Image.fromarray(speak(animal, shape).clip(0, 255).astype(np.uint8))
    cx, cy, size = ANIMALS[animal]["crop"]
    dx, dy, roll, zoom = pose
    scale = size / SIZE / zoom
    c, s = np.cos(roll) * scale, np.sin(roll) * scale
    half = SIZE / 2
    matrix = (c, -s, cx + dx - c * half + s * half, s, c, cy + dy - s * half - c * half)
    shot = picture.transform(
        (SIZE, SIZE), Image.Transform.AFFINE, matrix, Image.Resampling.BICUBIC
    )
    pixels = np.asarray(shot, np.float32) * gain
    if grain is not None:
        pixels += grain.normal(0, 2.2, pixels.shape)
    return pixels.clip(0, 255).astype(np.uint8)
