"""Reference checkout policy that reads the printed fields from the RGB board."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from . import LANES, label_font, selection


@lru_cache
def _glyphs(text, size, bold, width, height):
    image = Image.new("L", (width, height))
    ImageDraw.Draw(image).text((0, 0), text, fill=255, font=label_font(size, bold))
    return np.asarray(image) > 127


def _read(frame, x, y, width, height, size, choices, *, bold=False):
    patch = frame[y : y + height, x : x + width]
    # Threshold halfway between the printed ink and the sign background.
    # The red channel also separates the orange CLOSED label from its cream card.
    red = patch[:, :, 0].astype(int)
    mask = red < (red.max() + red.min()) / 2
    return min(
        choices,
        key=lambda t: np.count_nonzero(mask != _glyphs(t, size, bold, width, height)),
    )


def read_signs(frame):
    items = int(
        _read(
            frame,
            25,
            96,
            290,
            32,
            23,
            ("Your basket    8 items", "Your basket    12 items"),
            bold=True,
        ).split()[2]
    )
    card = _read(
        frame, 565, 96, 270, 32, 23, ("Paying with cash", "Paying with card"), bold=True
    ).endswith("card")
    lanes = []
    for number in range(1, LANES + 1):
        x = 28 + (number - 1) * 187
        wait = _read(
            frame,
            x,
            332,
            155,
            30,
            20,
            ("CLOSED", "1 min wait", "2 min wait", "4 min wait", "6 min wait"),
            bold=True,
        )
        limit = _read(
            frame, x, 268, 160, 22, 16, ("Any basket size", "10 items or less")
        )
        payment = _read(frame, x, 294, 160, 22, 16, ("Cash or card", "Card only"))
        lanes.append(
            (
                None if wait == "CLOSED" else int(wait.split()[0]),
                limit.startswith("10"),
                payment == "Card only",
            )
        )
    return items, card, lanes


def grocery_policy(frame):
    items, card, lanes = read_signs(frame)
    eligible = {
        number: wait
        for number, (wait, limited, card_only) in enumerate(lanes, 1)
        if wait is not None and (not limited or items <= 10) and (not card_only or card)
    }
    return selection(list(eligible), min(eligible, key=eligible.get))
