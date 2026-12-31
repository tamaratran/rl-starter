"""Photographs of the bedroom the hub sits in, with its screen and the wall calendar filled in.

The pictures in art/ were rendered once by build.py with the screen white and black and the
calendar blank. Mixing the two by what the screen shows needs only Pillow and numpy.
"""

import calendar as months
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.fonts import sans

ART = Path(__file__).parent / "art"
VIEWS = ("room", "close")  # from across the room, and from just in front of the hub
PLACES = json.loads((ART / "room.json").read_text())
RED, PAGE = "#7a2f24", "#ffffff"


@lru_cache
def render(view, name):
    with Image.open(ART / f"{view}-{name}.jpg") as picture:
        return (np.asarray(picture.convert("RGB"), np.float32) / 255) ** 2.2  # as light


def calendar(day):
    """The page of a wall calendar: `day`'s month, with each day up to it crossed off."""
    image = Image.new("RGB", (700, 900), PAGE)
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, 700, 230), fill=RED)
    d.text((350, 95), f"{day:%B}".upper(), font=sans(92, True), fill=PAGE, anchor="mm")
    d.text((350, 185), str(day.year), font=sans(50), fill=PAGE, anchor="mm")
    for k, name in enumerate("MTWTFSS"):
        d.text((70 + k * 93, 285), name, font=sans(30, True), fill=RED, anchor="mm")
    for row, week in enumerate(months.monthcalendar(day.year, day.month)):
        for column, number in enumerate(week):
            if not number:
                continue
            x, y = 70 + column * 93, 370 + row * 105
            d.text((x, y), str(number), font=sans(40), fill="#222222", anchor="mm")
            if number <= day.day:
                d.line((x - 26, y + 24, x + 26, y - 24), fill="#b3261e", width=5)
    return image


def laid(picture, corners, size):
    """`picture` stretched over four corners of a photograph, and the patch it covers."""
    wide, tall = size
    quad = [(x * wide, y * tall) for x, y in corners]
    source = [
        (0, 0),
        (picture.width, 0),
        (picture.width, picture.height),
        (0, picture.height),
    ]
    rows, right = [], []
    for (x, y), (u, v) in zip(quad, source):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        right += [u, v]
    warp = np.linalg.solve(np.array(rows, float), np.array(right, float))
    patch = Image.new("L", size, 0)
    ImageDraw.Draw(patch).polygon(quad, fill=255)
    spread = picture.convert("RGB").transform(size, Image.Transform.PERSPECTIVE, warp, Image.Resampling.BICUBIC)  # fmt: skip
    return (np.asarray(spread, np.float32) / 255) ** 2.2, np.asarray(patch, np.float32)[..., None] / 255  # fmt: skip


def photograph(env, view="room"):
    """The room as it is now: the hub showing `env.shown`, the calendar where it was left."""
    lit, dark = render(view, "lit"), render(view, "dark")
    size = (lit.shape[1], lit.shape[0])
    shown, on = laid(env.shown, PLACES[view]["screen"], size)
    light = dark + (lit - dark) * (on * shown + (1 - on) * shown.mean())
    page, on = laid(calendar(env.synced), PLACES[view]["calendar"], size)
    light = light * (on * page + 1 - on)
    image = Image.fromarray((np.clip(light, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))
    image.info["lossy"] = True  # a photograph: sent as JPEG
    return image
