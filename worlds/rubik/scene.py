"""Photograph the cube on a table from the front, and again from behind after turning it over."""

from functools import cache
from math import cos, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from worlds.fonts import sans

from .geometry import FACES

WIDTH, HEIGHT = 720, 400
SS = 2
PAINT = ("#f2f0ea", "#f07a1c", "#16a34f", "#d3202c", "#1f5fd0", "#f4d21f")
PLASTIC = np.array([14, 14, 16])
LIGHT = np.array([-0.35, 0.8, 0.5]) / np.linalg.norm([-0.35, 0.8, 0.5])


def camera(yaw, pitch):
    """Rows: picture-right, picture-up, toward the camera."""
    y, p = radians(yaw), radians(pitch)
    toward = np.array([sin(y) * cos(p), sin(p), cos(y) * cos(p)])
    right = np.array([cos(y), 0, -sin(y)])
    return np.array([right, np.cross(toward, right), toward])


# Second picture: the cube picked up and turned so its bottom is on top.
OVER = np.array([[0.0, 0, -1], [0, -1, 0], [-1, 0, 0]])
VIEWS = (
    ("Top, front (left) and right faces", np.eye(3)),
    ("Turned over: bottom, left (left) and back faces", OVER),
)


@cache
def _table(side):
    image = Image.new("RGB", (side, side))
    draw = ImageDraw.Draw(image)
    for i in range(side // 2, side, 4):  # a wooden table receding from a pale wall
        shade = 0.72 + 0.28 * (i - side / 2) / (side / 2)
        draw.rectangle(
            (0, i, side, i + 4), fill=tuple(int(v * shade) for v in (150, 112, 78))
        )
    for i in range(0, side // 2, 4):
        shade = 0.82 + 0.18 * i / (side / 2)
        draw.rectangle(
            (0, i, side, i + 4), fill=tuple(int(v * shade) for v in (214, 210, 202))
        )
    return image


def table(side):
    return _table(side).copy()


def frame(size):
    """Width and height of the picture: doubled from five layers up to keep stickers legible."""
    zoom = 1 if size <= 4 else 2
    return WIDTH * zoom, HEIGHT * zoom


def shot(stickers, size, turn, across=360):
    """One square picture of the cube, `across` pixels wide after shrinking."""
    side = across * SS
    image = table(side)
    eye = camera(38, 28)
    distance, focal, scale = 9.0, 9.0 * 0.5, 1 / size  # the cube is two units across

    def project(point):
        seen = eye @ (turn @ np.asarray(point, float) * scale)
        zoom = focal / (distance - seen[2])
        return (
            side / 2 + seen[0] * zoom * side * 0.42,
            side * 0.54 - seen[1] * zoom * side * 0.42,
        )

    shadow = Image.new("L", (side, side), 0)
    low = -float(size)
    corners = [
        (a, low, b)
        for a, b in ((-size, -size), (size, -size), (size, size), (-size, size))
    ]
    # The lamp is up and to the left, so the shadow falls to the right on the table.
    ImageDraw.Draw(shadow).polygon(
        [
            project(
                np.linalg.inv(turn) @ (np.array(c) + (0.5 * size * (i in (1, 2)), 0, 0))
            )
            for i, c in enumerate(corners)
        ],
        fill=150,
    )
    image.paste((40, 28, 20), mask=shadow.filter(ImageFilter.GaussianBlur(side / 40)))
    draw = ImageDraw.Draw(image)
    index = 0
    for normal, right, down in FACES.values():
        normal, right, down = (np.array(v) for v in (normal, right, down))
        facing = turn @ normal
        visible = facing @ eye[2] > 0.05
        glow = 0.74 + 0.26 * max(0.0, float(facing @ LIGHT))
        if visible:
            edge = [
                normal * size + a * size * right + b * size * down
                for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
            draw.polygon(
                [project(p) for p in edge],
                fill=tuple(int(v) for v in PLASTIC * (0.7 + glow / 2)),
            )
        for row in range(size):
            for col in range(size):
                color = stickers[index]
                index += 1
                if not visible:
                    continue
                at = (
                    normal * size
                    + (2 * col - size + 1) * right
                    + (2 * row - size + 1) * down
                )
                tile = [
                    at + 0.86 * (a * right + b * down)
                    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))
                ]
                paint = np.array([int(PAINT[color][i : i + 2], 16) for i in (1, 3, 5)])
                draw.polygon(
                    [project(p) for p in tile],
                    fill=tuple(int(v) for v in np.minimum(255, paint * glow)),
                )
    return image.resize((across, across), Image.Resampling.LANCZOS)


def render(stickers, size):
    width, height = frame(size)
    zoom = width // WIDTH
    image = Image.new("RGB", (width, height), "#17181a")
    draw = ImageDraw.Draw(image)
    for i, (label, turn) in enumerate(VIEWS):
        image.paste(shot(stickers, size, turn, 360 * zoom), (i * 360 * zoom, 40 * zoom))
        draw.text(
            ((i * 360 + 180) * zoom, 20 * zoom),
            label,
            anchor="mm",
            font=sans(15 * zoom),
            fill="#f4f3ee",
        )
    return image
