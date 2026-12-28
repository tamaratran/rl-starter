"""Photograph the Mirror cube on a table from the front, and again turned over."""

import numpy as np
from PIL import Image, ImageDraw

from worlds.fonts import sans
from worlds.raytrace import Camera, box, photograph

ACROSS = 480
WIDTH, HEIGHT = 2 * ACROSS, ACROSS + 40
SCALE = 1 / 3.7  # the block is about six units across, lumps reach a little further
RIM = 0.11  # black plastic showing round each mirrored sticker
CHROME = np.array([0.93, 0.94, 0.96], np.float32)
PLASTIC = np.array([0.012, 0.012, 0.014], np.float32)
# Second picture: the cube picked up and turned so its bottom is on top.
OVER = np.array([[0.0, 0, -1], [0, -1, 0], [-1, 0, 0]])
VIEWS = (
    ("Top, front (left) and right", np.eye(3)),
    ("Turned over: bottom, left (left) and back", OVER),
)
CAMERA = (4.6, 4.1, 6.0)


def shot(boxes, turn):
    """One photograph of the cube resting on the table."""
    ends = boxes @ turn.T * SCALE
    low, high = ends.min(axis=1), ends.max(axis=1)
    pieces = [box(a, b) for a, b in zip(low, high, strict=True)]
    floor = float(low[:, 1].min())
    middle = np.array([0, (floor + high[:, 1].max()) / 2, 0])

    def surface(piece, side, at):
        axis, sign = side % 3, np.where(side < 3, 1.0, -1.0)
        normal = np.zeros_like(at)
        normal[np.arange(len(at)), axis] = sign
        # How close the point is to each edge of its face, as a share of the rim's width.
        near = np.minimum(at - low[piece], high[piece] - at) / (RIM * SCALE)
        near[np.arange(len(at)), axis] = np.inf
        edge = near.argmin(axis=1)
        depth = near.min(axis=1)
        rim = depth < 1
        # Round the plastic off toward the neighbouring face so it catches the light.
        lean = np.zeros_like(at)
        rows = np.arange(len(at))
        outward = np.where(
            (at - low[piece])[rows, edge] < (high[piece] - at)[rows, edge], -1.0, 1.0
        )
        lean[rows, edge] = outward
        bend = np.where(rim, (1 - np.clip(depth, 0, 1)) ** 2, 0)[:, None]
        normal = normal + bend * lean
        # The foil is brushed, not a perfect mirror: scatter what it reflects a little.
        normal += (
            np.random.default_rng(len(at)).normal(0, 0.035, at.shape) * ~rim[:, None]
        )
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        paint = np.where(rim[:, None], PLASTIC, CHROME * 0.7)
        shine = np.where(rim, 0.05, 0.6).astype(np.float32)
        return paint.astype(np.float32), shine, normal.astype(np.float32)

    camera = Camera(CAMERA + middle * (0, 1, 0), middle, zoom=2.1)
    return photograph(pieces, surface, camera, floor, (ACROSS, ACROSS))


def render(boxes):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#17181a")
    draw = ImageDraw.Draw(image)
    from worlds import walkthrough

    photograph = shot
    if walkthrough.enabled:
        from .walk import photograph

    for i, (label, turn) in enumerate(VIEWS):
        image.paste(photograph(boxes, turn), (i * ACROSS, 40))
        draw.text(
            (i * ACROSS + ACROSS // 2, 20),
            label,
            anchor="mm",
            font=sans(17),
            fill="#f4f3ee",
        )
    return image
