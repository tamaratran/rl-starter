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
OBSTACLE = (214, 92, 84)
FUEL = (242, 198, 92)


def pixel(p):
    return LEFT + p[0] * CELL, TOP + p[1] * CELL


@lru_cache(maxsize=256)
def deck(airlock, panel, obstacles=()):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#0e1724")
    d = ImageDraw.Draw(image)
    for row in range(ROWS):
        for col in range(COLS):
            x, y = pixel((col, row))
            d.point((x, y), fill="#607382")
    a, b = pixel(airlock), pixel(panel)
    d.line((a, b), fill="#33434e", width=2)
    for obs in obstacles:
        ox, oy = pixel(obs)
        d.rectangle((ox - 4, oy - 4, ox + 4, oy + 4), fill=OBSTACLE, outline="#782c28")
    for p, col in [(a, "#93a6ae"), (b, "#587094")]:
        x, y = p
        d.rounded_rectangle((x - 6, y - 5, x + 6, y + 5), 2, fill=col)
    d.text((5, 0), "O2", fill="#cdd8df")
    d.text((5, 10), "N2", fill="#e6cf99")
    return image


def observe(env):
    obstacles = getattr(env, "obstacles", ())
    im = deck(env.airlock, env.panel, obstacles).copy()
    d = ImageDraw.Draw(im)
    x, y = pixel(env.position)
    tx, ty = pixel(env.target)
    d.line((pixel(env.airlock), (x, y)), fill="#b1a895")
    d.rectangle((tx - 4, ty - 4, tx + 4, ty + 4), outline=TARGET)
    d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=SUIT)
    d.rectangle((x - 2, y - 2, x + 2, y - 1), fill="#4e777e")
    d.line((24, 5, 24 + env.oxygen * 2, 5), fill=VECTOR, width=2)
    prop = getattr(env, "propellant", 0)
    if prop > 0:
        d.line((24, 14, 24 + prop * 3, 14), fill=FUEL, width=2)
    # 5x5 compass grid shows two-axis drift in [-2, 2].
    vx, vy = env.velocity
    d.line((111, 9, 131, 9), fill="#466071")
    d.line((121, 1, 121, 17), fill="#466071")
    dx, dy = 121 + vx * 4, 9 + vy * 4
    d.ellipse((dx - 1, dy - 1, dx + 1, dy + 1), fill=VECTOR)
    d.text(
        (5, 92), "RETURN TO LOCK" if env.repaired else "REPAIR PANEL", fill="#cad6de"
    )
    return np.asarray(im)
