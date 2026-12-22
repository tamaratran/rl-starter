"""Photograph a few millimetres of a record whose groove holds a slow tune."""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from worlds.fonts import sans

RPM = 45.0
TURN = 60.0 / RPM  # seconds a turn
PITCH = 0.20  # mm from one groove to the next
WIDTH = 0.065  # mm across the groove at the surface
FIELD = (12.0, 3.4)  # mm in the picture
PX = 150  # pixels a millimetre
RULE = 70  # pixels of rule under the picture
LOUD = 0.030  # mm the groove swings for middle C
LETTERS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def hertz(note):
    """The pitch of a note written like C4 or F#3."""
    step = LETTERS[note[0]] + (note[1] == "#") + 12 * (int(note[-1]) + 1)
    return 440.0 * 2 ** ((step - 69) / 12)


def swing(note):
    """How far the groove swings to each side: a cutter cuts high notes smaller."""
    return min(0.045, LOUD * (hertz("C4") / hertz(note)) ** 0.7)


def photograph(tune, radius, seed):
    """The picture of `tune`, one note a turn, whose first note's groove is `radius` mm out.

    One silent turn of groove runs before the tune and one after it.
    """
    rng = np.random.default_rng(seed)
    ss = 2
    w, h = int(FIELD[0] * PX * ss), int(FIELD[1] * PX * ss)
    tilt = rng.uniform(-0.02, 0.02)
    x = (np.arange(w) / (PX * ss) - FIELD[0] / 2)[None, :]
    y = (np.arange(h) / (PX * ss))[:, None]
    x, y = x * np.cos(tilt) - y * np.sin(tilt), x * np.sin(tilt) + y * np.cos(tilt)
    grooves = [None, *tune, None]
    spare = FIELD[1] - PITCH * len(grooves)
    top = spare * rng.uniform(0.35, 0.65)
    down = top + radius + PITCH  # the spindle is below the picture
    r = np.hypot(x, down - y)
    turn = 0.5 + np.arctan2(x, down - y) / (2 * np.pi)  # the needle moves left to right
    depth = np.zeros_like(r)
    for k, note in enumerate(grooves):
        centre = radius + PITCH - PITCH * (k + turn) + PITCH * 0.5
        if note:
            phase = 2 * np.pi * hertz(note) * turn * TURN + rng.uniform(0, 2 * np.pi)
            centre = centre + swing(note) * (
                np.sin(phase)
                + 0.28 * np.sin(2 * phase + rng.uniform(0, 2 * np.pi))
                + 0.12 * np.sin(3 * phase + rng.uniform(0, 2 * np.pi))
            )
        off = np.abs(r - centre)
        depth = np.where(off < WIDTH / 2, WIDTH / 2 - off, depth)
    # A lamp low over the record from the upper left: the groove wall facing it shines.
    gy, gx = np.gradient(depth, 1 / (PX * ss))
    facing = np.clip(gx * 0.35 + gy * 0.94, 0, 1)
    land = (
        0.47
        + 0.05 * np.sin(x * 0.9 + rng.uniform(0, 6))
        + 0.03 * rng.standard_normal(r.shape)
    )
    shade = np.where(depth > 0, 0.06 + 0.95 * facing**1.5, land)
    shade *= 0.85 + 0.25 * np.exp(-((x - rng.uniform(-4, 4)) ** 2) / 30)
    out = Image.fromarray(np.uint8(np.clip(shade, 0, 1) * 255))
    draw = ImageDraw.Draw(out)
    for _ in range(int(rng.integers(14, 26))):  # dust
        px, py, s = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(1.5, 5) * ss
        draw.ellipse(
            [px - s, py - s * rng.uniform(0.5, 1), px + s, py + s],
            fill=int(rng.uniform(170, 250)),
        )
    for _ in range(int(rng.integers(1, 4))):  # fibres and hairline scratches
        px, py = rng.uniform(0, w), rng.uniform(0, h)
        a, long = rng.uniform(0, np.pi), rng.uniform(40, 220) * ss
        draw.line(
            [px, py, px + long * np.cos(a), py + long * np.sin(a)],
            fill=int(rng.uniform(140, 220)),
            width=ss,
        )
    out = out.filter(ImageFilter.GaussianBlur(0.9 * ss)).resize(
        (w // ss, h // ss), Image.Resampling.LANCZOS
    )
    grey = np.asarray(out).astype(float) + rng.normal(0, 5, (h // ss, w // ss))
    rgb = np.stack([grey * 0.97, grey, grey * 0.96], -1)
    both = Image.new("RGB", (out.width, out.height + RULE), (196, 198, 200))
    both.paste(Image.fromarray(np.uint8(np.clip(rgb, 0, 255))))
    d = ImageDraw.Draw(both)
    font = sans(18)
    for half in range(int(FIELD[0] * 2) + 1):
        at = half * PX // 2
        d.line(
            [at, out.height, at, out.height + (16 if half % 2 else 30)],
            fill=(20, 20, 20),
            width=2,
        )
        if half % 2 == 0 and half // 2 < FIELD[0]:
            d.text((at + 5, out.height + 34), str(half // 2), (20, 20, 20), font)
    d.text((out.width - 60, out.height + 46), "mm", (20, 20, 20), font)
    return both
