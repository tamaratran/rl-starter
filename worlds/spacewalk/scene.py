"""The suit's station-relative navigation display, shared by Gym and MCP."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

COLS, ROWS, CELL = 11, 7, 10
LEFT, TOP = 12, 23
WIDTH, HEIGHT = 136, 108
SUIT = (213, 244, 242)
TARGET = (255, 169, 62)
VECTOR = (112, 233, 209)


def pixel(p):
    return LEFT + p[0] * CELL, TOP + p[1] * CELL


@lru_cache(maxsize=256)
def deck(airlock, panel):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#0e1724")
    d = ImageDraw.Draw(image)
    for row in range(ROWS):
        for col in range(COLS):
            x, y = pixel((col, row))
            d.point((x, y), fill="#607382")
    a, b = pixel(airlock), pixel(panel)
    d.line((a, b), fill="#60717a", width=3)
    for p, col in [(a, "#93a6ae"), (b, "#587094")]:
        x, y = p
        d.rounded_rectangle((x - 6, y - 5, x + 6, y + 5), 2, fill=col)
    d.text((5, 2), "O2", fill="#cdd8df")
    return image


def observe(env):
    im = deck(env.airlock, env.panel).copy()
    d = ImageDraw.Draw(im)
    x, y = pixel(env.position)
    tx, ty = pixel(env.target)
    d.line((pixel(env.airlock), (x, y)), fill="#b1a895")
    d.rectangle((tx - 4, ty - 4, tx + 4, ty + 4), outline=TARGET)
    d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=SUIT)
    d.rectangle((x - 2, y - 2, x + 2, y - 1), fill="#4e777e")
    d.line((24, 8, 24 + env.oxygen * 2, 8), fill=VECTOR, width=3)
    # Nine compass ticks show the current two-axis drift.
    vx, vy = env.velocity
    d.line((115, 9, 127, 9), fill="#466071")
    d.line((121, 3, 121, 15), fill="#466071")
    dx, dy = 121 + vx * 5, 9 + vy * 5
    d.ellipse((dx - 1, dy - 1, dx + 1, dy + 1), fill=VECTOR)
    d.text(
        (5, 90), "RETURN TO LOCK" if env.repaired else "REPAIR PANEL", fill="#cad6de"
    )
    return np.asarray(im)
