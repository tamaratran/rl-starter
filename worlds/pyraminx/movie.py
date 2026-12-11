"""Project the same facelets as the unfolded agent observation into a spectator camera."""

from functools import lru_cache
from math import pi, sin

import numpy as np
from PIL import Image, ImageDraw

from .geometry import AXES, MOVES, TILES, TURNS, VERTICES, moving, rotate
from .scene import COLORS, DARK, render

SURFACE = TILES @ VERTICES / 3
EYE_X = np.array([1, 0, 0])
EYE_Y = np.array([0, 1, 0])


@lru_cache
def backdrop(size):
    w, h = size
    y, x = np.ogrid[:h, :w]
    glow = np.exp(-((x - w * 0.43) ** 2 + (y - h * 0.36) ** 2) / (w * 0.65) ** 2)
    shadow = np.exp(
        -(((x - w * 0.5) / (w * 0.24)) ** 2) - ((y - h * 0.8) / (h * 0.035)) ** 2
    )
    base = (
        np.array([20, 26, 34])
        + glow[:, :, None] * np.array([29, 34, 40])
        - shadow[:, :, None] * 18
    )
    return Image.fromarray(base.astype(np.uint8))


def solid(stickers, yaw=-55, pitch=12, *, move=None, fraction=0, size=(550, 540)):
    points = SURFACE.copy()
    colors = [COLORS[c] for c in stickers]
    if move is not None:
        vertex = AXES.index(move[0].upper())
        axis = VERTICES[vertex]
        angle = (120 if move.endswith("'") else -120) * fraction
        mask = moving(move)
        points[mask] = rotate(points[mask], axis, angle)
        # Dark plastic at the exposed slice, on both sides of the plane.
        other = np.delete(VERTICES, vertex, axis=0)
        t = 2 / 3 if move[0].isupper() else 1 / 3
        cut = (1 - t) * axis + t * other
        points = np.concatenate((points, [cut, rotate(cut, axis, angle)]))
        colors.extend([(30, 32, 35)] * 2)
    view = rotate(rotate(points, EYE_Y, yaw), EYE_X, pitch)
    w, h = size
    image = backdrop(size).copy()
    draw = ImageDraw.Draw(image)
    scale = min(w, h) * 0.44
    screen = view[:, :, :2] * [scale, -scale] + [w * 0.5, h * 0.55]
    normals = np.cross(view[:, 1] - view[:, 0], view[:, 2] - view[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    for i in np.argsort(view[:, :, 2].mean(axis=1)):
        if i < len(TILES) and normals[i, 2] <= 0:
            continue
        triangle = screen[i]
        draw.polygon([tuple(p) for p in triangle], fill="#14191d")
        inset = triangle.mean(axis=0) + 0.91 * (triangle - triangle.mean(axis=0))
        light = 0.8 + 0.2 * max(0, np.dot(normals[i], [-0.25, 0.5, 0.81]))
        color = tuple((np.array(colors[i]) * light).astype(int))
        draw.polygon([tuple(p) for p in inset], fill=color)
    return image


def frames(env, step, action):
    from worlds.headless.views import FRAME, fit_view, split_at

    from . import LIMIT

    w, h = FRAME
    cut = split_at(w)

    def pair(net, tetra):
        frame = Image.new("RGB", FRAME, "#101318")
        frame.paste(fit_view(Image.fromarray(net), (cut, h), DARK))
        frame.paste(tetra, (cut + 2, 0))
        return frame

    current = render(env.stickers)
    size = (w - cut - 2, h)
    progress = f"Twists {step}/{LIMIT}"
    if action is None:
        yield pair(current, solid(env.stickers, size=size)), "Scramble", progress, 16
        return
    name = MOVES[action]
    vertex = {"U": "Up", "L": "Left", "R": "Right", "B": "Back"}[name[0].upper()]
    label = f"{name}  ·  {vertex} {'layer' if name[0].isupper() else 'tip'}"
    before = env.stickers[TURNS[action ^ 1]]
    previous = render(before)
    for tick in range(1, 17):
        t = tick / 16
        # Ease from one exact sticker permutation to the next.
        t = t * t * (3 - 2 * t)
        tetra = (
            solid(env.stickers, size=size)
            if tick == 16
            else solid(before, move=name, fraction=t, size=size)
        )
        yield (
            pair(current if tick == 16 else previous, tetra),
            label,
            progress,
            5 if tick == 16 else 1,
        )
    if env.info()["score"]:
        for tick in range(1, 73):
            t = tick / 72
            tetra = solid(
                env.stickers,
                yaw=-55 + t * 360,
                pitch=12 - 72 * sin(pi * t) ** 2,
                size=size,
            )
            yield pair(current, tetra), "Four solved faces", progress, 1
