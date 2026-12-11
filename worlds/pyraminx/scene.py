"""The unfolded tetrahedron. All four faces and all 36 sticker colors are visible."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry import AXES, TILES

WIDTH, HEIGHT = 360, 322
COLORS = ((243, 76, 69), (63, 150, 244), (45, 197, 145), (255, 202, 68))
DARK = "#19212b"
U, L, R = (180, 25), (100, 164), (260, 164)
# Each face unfolds about an edge of the front face. B occurs at all three outer corners.
NET = np.array(
    [[U, L, R, back] for back in [(180, 303), (340, 25), (20, 25), (180, 303)]]
)
POLYGONS = np.array([tile @ NET[i // 9] / 3 for i, tile in enumerate(TILES)])
SAMPLES = np.rint(POLYGONS.mean(axis=1)).astype(int)
POINTS = [list(map(tuple, p.round().astype(int).tolist())) for p in POLYGONS]
# Each palette color has a distinct red channel.
COLOR_INDEX = np.zeros(256, dtype=np.uint8)
COLOR_INDEX[[c[0] for c in COLORS]] = range(4)


@lru_cache
def labels():
    img = Image.new("RGBA", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=13)
    for name, (x, y) in zip(
        AXES[:3] + "BBB", [U, L, R, (340, 25), (20, 25), (180, 303)]
    ):
        draw.ellipse((x - 9, y - 9, x + 9, y + 9), fill=DARK)
        draw.text((x, y), name, font=font, fill="white", anchor="mm")
    return img


def render(stickers):
    img = Image.new("RGB", (WIDTH, HEIGHT), DARK)
    draw = ImageDraw.Draw(img)
    for points, color in zip(POINTS, stickers):
        draw.polygon(points, fill=COLORS[color], outline=DARK, width=2)
    overlay = labels()
    img.paste(overlay, mask=overlay)
    return np.asarray(img)


def read_stickers(frame):
    return COLOR_INDEX[frame[SAMPLES[:, 1], SAMPLES[:, 0], 0]]
