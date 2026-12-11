"""The complete cube unfolded; sticker centers also form the policy input."""

from functools import lru_cache
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry import FACES

WIDTH, HEIGHT, SIZE = 480, 340, 44
COLORS = ("#f4f1df", "#f18c47", "#36ae87", "#dc6165", "#6199e6", "#f4cd53", "#f4f1df")
NAMES = ("white", "orange", "green", "red", "blue", "yellow")
NET = ((1, 0), (0, 1), (1, 1), (2, 1), (3, 1), (1, 2))
ORIGINS = [(11 + c * 116, 4 + r * 111) for c, r in NET]
POSITIONS = [
    (x + 3 + (i % 2) * SIZE, y + 19 + (i // 2) * SIZE)
    for x, y in ORIGINS
    for i in range(4)
]
FONT = ImageFont.load_default(size=14)


@lru_cache
def background():
    img = Image.new("RGB", (WIDTH, HEIGHT), "#20262d")
    draw = ImageDraw.Draw(img)
    for face, name, (x, y) in zip(FACES, NAMES, ORIGINS):
        draw.text((x + 4, y), f"{face} / {name}", font=FONT, fill="#e2e6e7")
        draw.rounded_rectangle(
            (x, y + 16, x + 2 * SIZE + 5, y + 2 * SIZE + 21), radius=8, fill="#101519"
        )
    return img


@lru_cache
def sticker(index):
    image = Image.new("RGB", (SIZE, SIZE), "#101519")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((2, 2, SIZE - 3, SIZE - 3), radius=7, fill=COLORS[index])
    if index == 6:
        points = []
        for i in range(10):
            angle = i * pi / 5 - pi / 2
            r = 12 if i % 2 == 0 else 5.5
            points.append((SIZE / 2 + r * cos(angle), SIZE / 2 + r * sin(angle)))
        draw.polygon(points, fill="#15232c")
    return image


def render(stickers):
    img = background().copy()
    for pos, color in zip(POSITIONS, stickers):
        img.paste(sticker(int(color)), pos)
    # The top, front and right faces meet at the same front-right corner.
    draw = ImageDraw.Draw(img)
    for face, origin, right, down in (
        ("U", (353, 5), (25, 12), (-25, 12)),
        ("F", (303, 29), (25, 12), (0, 25)),
        ("R", (353, 53), (25, -12), (0, 25)),
    ):
        offset = list(FACES).index(face) * 4
        for tile in range(4):
            row, col = divmod(tile, 2)
            points = [
                (
                    origin[0] + (col + c) * right[0] + (row + r) * down[0],
                    origin[1] + (col + c) * right[1] + (row + r) * down[1],
                )
                for c, r in ((0, 0), (1, 0), (1, 1), (0, 1))
            ]
            color = stickers[offset + tile]
            draw.polygon(points, fill=COLORS[color], outline="#18232b", width=2)
            if color == 6:
                x, y = ((a + b) / 2 for a, b in zip(points[0], points[2]))
                draw.polygon(
                    [
                        (
                            x + (6 if i % 2 == 0 else 2.8) * cos(i * pi / 5 - pi / 2),
                            y + (6 if i % 2 == 0 else 2.8) * sin(i * pi / 5 - pi / 2),
                        )
                        for i in range(10)
                    ],
                    fill="#15232c",
                )
    return np.asarray(img)


# The center of the starred white sticker is dark; all other centers show their color.
SAMPLE_X, SAMPLE_Y = np.array(POSITIONS).T + SIZE // 2


def observation_key(frame):
    # All seven sticker centers have distinct green-channel values.
    return frame[SAMPLE_Y, SAMPLE_X, 1].tobytes().hex()
