"""Draw the venue and its visible navigation markers."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLS, ROWS, CELL = 9, 10, 26
TOP = 40
WIDTH, HEIGHT = COLS * CELL, TOP + ROWS * CELL
PLAYER = (83, 231, 207)
FRIEND = (255, 201, 93)
GUEST = (176, 146, 218)
CLOCK = (225, 233, 246)


@lru_cache
def floor():
    im = Image.new("RGB", (WIDTH, HEIGHT), "#121321")
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((36, 3, WIDTH - 36, 33), 8, fill="#46365d")
    draw.text(
        (WIDTH // 2, 17),
        "STAGE",
        anchor="mm",
        fill="#f7d4ff",
        font=ImageFont.load_default(size=15),
    )
    for row in range(ROWS):
        for col in range(COLS):
            x, y = col * CELL, TOP + row * CELL
            draw.rectangle(
                (x + 1, y + 1, x + CELL - 1, y + CELL - 1),
                fill="#242437" if (row + col) % 2 else "#29283b",
            )
    return im


def render(player, friend, crowd, remaining, reason):
    im = floor().copy()
    draw = ImageDraw.Draw(im)
    for (col, row), color in [(p, GUEST) for p in crowd] + [
        (friend, FRIEND),
        (player, PLAYER),
    ]:
        x, y = col * CELL + CELL // 2, TOP + row * CELL + CELL // 2
        draw.rounded_rectangle((x - 8, y - 2, x + 8, y + 8), 5, fill=color)
        draw.ellipse((x - 5, y - 9, x + 5, y + 1), fill=color, outline="#292332")
        draw.point((x, y), fill=color)
        if color != GUEST:
            draw.ellipse((x - 11, y - 11, x + 11, y + 11), outline=color)
    if reason == "knockdown":
        x, y = player[0] * CELL + CELL // 2, TOP + player[1] * CELL + CELL // 2
        draw.line((x - 9, y - 9, x + 9, y + 9), fill="#ff6c5d", width=3)
        draw.line((x + 9, y - 9, x - 9, y + 9), fill="#ff6c5d", width=3)
    draw.text((5, 16), f"{remaining}s", anchor="lm", fill="white")
    if remaining:
        draw.rectangle((0, TOP - 3, remaining * 10 - 1, TOP - 2), fill=CLOCK)
    return np.asarray(im)
