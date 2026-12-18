"""Photograph the Megaminx on a table from the front and from behind, then turned over."""

from functools import cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from worlds.fonts import sans
from worlds.raytrace import Camera, photograph

from .geometry import NORMALS, around, point

SHOT = (600, 450)
BAR = 34
WIDTH, HEIGHT = 2 * SHOT[0], 2 * (SHOT[1] + BAR)
PAINT = (
    "#f4f2ea", "#c8161d", "#0b7a36", "#6a2c9c", "#f6d30d", "#1741a8",
    "#5db9ea", "#f06a10", "#86d43c", "#f27fb2", "#6b4226", "#8c9096",
)  # fmt: skip
PLASTIC = np.array([0.012, 0.012, 0.014], np.float32)
# Turned over: picked up and rolled toward the viewer until the top face is underneath.
OVER = np.diag([1.0, -1, -1])
VIEWS = (
    ("1. On the table, from the front", np.eye(3), 1),
    ("2. Not moved, from behind", np.eye(3), -1),
    ("3. Turned over, from the front", OVER, 1),
    ("4. Turned over and not moved, from behind", OVER, -1),
)
CAMERA = np.array([0, 4.6, 6.6])  # in front of the table and above it
CUT = 0.42  # how far out from the centre of a face its middle sticker reaches
GRID, SPAN = 720, 0.82  # the sticker map of one face: pixels across, and half its width


def cross(a, b, c, d):
    """Where the line through a and b meets the line through c and d on the same face."""
    steps = np.linalg.lstsq(np.array([b - a, c - d]).T, c - a, rcond=None)[0]
    return a + steps[0] * (b - a)


@cache
def tiles():
    """The outline of every sticker, face by face: centre, five corners, five edges."""
    found = []
    for face in range(12):
        middle = NORMALS[face]
        outer = [point(c) for c in around(face)[0]]
        inner = [middle + CUT * (v - middle) for v in outer]
        # Each cut runs along one side of the middle sticker and on out to the rim.
        first = [
            cross(inner[i - 1], inner[i], outer[i], outer[(i + 1) % 5])
            for i in range(5)
        ]
        last = [
            cross(inner[(i + 2) % 5], inner[(i + 1) % 5], outer[i], outer[(i + 1) % 5])
            for i in range(5)
        ]
        found.append(inner)
        found += [[outer[i], first[i], inner[i], last[i - 1]] for i in range(5)]
        found += [[first[i], last[i], inner[(i + 1) % 5], inner[i]] for i in range(5)]
    return [np.array(t) for t in found]


@cache
def axes():
    """Each face's own right and up, so every face lays its stickers out alike."""
    right = np.array([point(around(f)[0][0]) - NORMALS[f] for f in range(12)])
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    return right, np.cross(NORMALS, right)


@cache
def chart():
    """One face drawn flat: which sticker is where (0 for plastic), and how the surface leans."""
    right, up = axes()
    which = Image.new("L", (GRID, GRID), 0)
    draw = ImageDraw.Draw(which)
    for n, tile in enumerate(tiles()[:11]):
        flat = np.stack(
            [(tile - NORMALS[0]) @ right[0], (tile - NORMALS[0]) @ up[0]], axis=1
        )
        # Pull every side in by the same width to leave black plastic between stickers.
        sides = np.roll(flat, -1, axis=0) - flat
        out = np.stack([sides[:, 1], -sides[:, 0]], axis=1)
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        out *= np.sign(np.sum(out * (flat - flat.mean(axis=0)), axis=1, keepdims=True))
        moved = [
            (flat[i] - 0.022 * out[i], flat[(i + 1) % len(flat)] - 0.022 * out[i])
            for i in range(len(flat))
        ]
        inset = [cross(*moved[i - 1], *moved[i]) for i in range(len(flat))]
        draw.polygon([tuple((p / SPAN + 1) * GRID / 2) for p in inset], fill=n + 1)
    which = np.asarray(which)
    # Stickers are a hair proud of the plastic with rounded edges: lean the surface there.
    height = np.asarray(
        Image.fromarray(np.uint8(which > 0) * 255).filter(
            ImageFilter.GaussianBlur(3.5)
        ),
        float,
    )
    down, across = np.gradient(height / 255)
    return which, (across * 1.6).astype(np.float32), (down * 1.6).astype(np.float32)


def shot(stickers, turn, side):
    """One photograph. ``side`` is 1 from the front, -1 with the camera walked round behind."""
    normals = (NORMALS @ turn.T).astype(np.float32)
    right, up = (a @ turn.T for a in axes())
    which, across, down = chart()
    paints = (
        np.array([[int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)] for c in PAINT])
        ** 2.2
    )
    stickers = np.asarray(stickers).reshape(12, 11)

    def surface(piece, face, at):
        off = at - normals[face]
        x = np.einsum("ij,ij->i", off, right[face])
        y = np.einsum("ij,ij->i", off, up[face])
        col = np.clip(((x / SPAN + 1) * GRID / 2).astype(int), 0, GRID - 1)
        row = np.clip(((y / SPAN + 1) * GRID / 2).astype(int), 0, GRID - 1)
        tile = which[row, col]
        paint = np.where(
            (tile > 0)[:, None],
            paints[stickers[face, np.maximum(tile, 1) - 1]],
            PLASTIC,
        )
        normal = (
            normals[face]
            - across[row, col, None] * right[face]
            - down[row, col, None] * up[face]
        )
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        shine = np.where(tile > 0, 0.07, 0.05).astype(np.float32)
        return paint.astype(np.float32), shine, normal.astype(np.float32)

    solid = [(normals, np.ones(12, np.float32), np.zeros(3, np.float32), 1.3)]
    camera = Camera(CAMERA * (1, 1, side), (0, -0.15, 0), zoom=2.35)
    return photograph(solid, surface, camera, -1.0, SHOT)


def render(stickers):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#17181a")
    draw = ImageDraw.Draw(image)
    for i, (label, turn, side) in enumerate(VIEWS):
        left, top = i % 2 * SHOT[0], i // 2 * (SHOT[1] + BAR)
        image.paste(shot(stickers, turn, side), (left, top + BAR))
        draw.text(
            (left + SHOT[0] // 2, top + BAR // 2),
            label,
            anchor="mm",
            font=sans(18),
            fill="#f4f3ee",
        )
    return image
