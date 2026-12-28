"""Walk the seeded Maze from eye level, one action per observation."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from . import GOAL, LARGEST, MOVES, WALL, layout

ACTIONS = ("forward", "back", "left", "right")
DIRECTIONS = tuple(MOVES[key] for key in "URDL")
WIDTH, HEIGHT = 576, 360
FOCAL, HORIZON, EYE = 220, 138, 0.56


def project(x, depth, height):
    scale = FOCAL / max(depth, 0.1)
    return WIDTH / 2 + x * scale, HORIZON + (EYE - height) * scale


def panel(pen, a, b, color):
    """Draw one wall face between two ground points, including its trim."""
    for bottom, top, paint in (
        (0, 0.09, "#704938"),
        (0.09, 0.62, color),
        (0.62, 1.16, color),
        (1.16, 1.22, "#ffd99a"),
    ):
        pen.polygon(
            [
                project(*a, bottom),
                project(*b, bottom),
                project(*b, top),
                project(*a, top),
            ],
            paint,
            "#875747",
        )


def view(grid, position, facing, trail):
    """Project tiles from far to near, with the camera centred on the current tile."""
    image = Image.new("RGB", (WIDTH, HEIGHT), "#dceaf0")
    pen = ImageDraw.Draw(image)
    pen.rectangle((0, HORIZON, WIDTH, HEIGHT), "#d5c3a8")
    row, col = position
    dr, dc = DIRECTIONS[facing]
    rows, cols = grid.shape

    for depth in range(12, -1, -1):
        near, far = depth - 0.5, depth + 0.5
        span = int(far * WIDTH / (2 * FOCAL) + 0.5)
        # At equal depth a nearer side wall can hide the tile beyond it.
        for x in sorted(range(-span, span + 1), key=abs, reverse=True):
            r = row + depth * dr + x * dc
            c = col + depth * dc - x * dr
            if not (0 <= r < rows and 0 <= c < cols):
                continue
            tile = grid[r, c]
            left, right = x - 0.5, x + 0.5
            if tile != WALL:
                floor = [
                    project(left, near, 0),
                    project(right, near, 0),
                    project(right, far, 0),
                    project(left, far, 0),
                ]
                pen.polygon(floor, "#eadbc1" if (r + c) % 2 else "#f5ead6", "#c6b698")
                if (r, c) in trail and depth:
                    cx, cy = project(x, depth, 0)
                    radius = 31 / depth
                    pen.ellipse(
                        (cx - radius, cy - radius / 2, cx + radius, cy + radius / 2),
                        "#007976",
                    )
                if tile == GOAL and depth:
                    pen.rectangle(
                        (project(x - 0.2, depth, 1.1), project(x + 0.2, depth, 0)),
                        "#20de66",
                        "#086c37",
                    )
                continue

            # Only the front and one side of a wall face the camera.
            if x:
                edge = left if x > 0 else right
                panel(pen, (edge, near), (edge, far), "#b77051")
            if depth:
                panel(pen, (left, near), (right, near), "#e69b72")
    return np.asarray(image)


class Maze3D(gym.Env):
    """Turning and bumping a wall each spend one move. Only entering G wins."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 3}

    def __init__(self, render_mode=None, rows=4, cols=5, limit=None):
        if not (2 <= rows <= LARGEST and 2 <= cols <= LARGEST):
            raise ValueError(f"A maze has 2 to {LARGEST} cells each way")
        self.rows, self.cols = rows, cols
        self.limit = 4 * rows * cols if limit is None else limit
        if not isinstance(self.limit, int) or self.limit < 1:
            raise ValueError("The move limit must be a positive integer")
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), np.uint8)
        self.closed = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.grid, self.position, self.goal, _ = layout(
            self.np_random, self.rows, self.cols
        )
        self.facing = next(i for i in range(4) if self.grid[self.neighbor(i)] != WALL)
        self.trail = set()
        self.remaining = self.limit
        self.closed = False
        return self.render(), {"moves_left": self.remaining, "blocked": False}

    def neighbor(self, direction):
        dr, dc = DIRECTIONS[direction]
        return self.position[0] + dr, self.position[1] + dc

    def step(self, action):
        if self.closed:
            raise RuntimeError("Reset before starting another walk")
        if not self.action_space.contains(action):
            raise ValueError("Unknown Maze3D action")
        move = ACTIONS[action]
        blocked = False
        if move in ("left", "right"):
            self.facing = (self.facing + (1 if move == "right" else -1)) % 4
        else:
            target = self.neighbor((self.facing + (2 if move == "back" else 0)) % 4)
            blocked = bool(self.grid[target] == WALL)
            if not blocked:
                self.trail.add(self.position)
                self.position = target
        self.remaining -= 1
        success = self.position == self.goal
        timeout = self.remaining == 0 and not success
        self.closed = success or timeout
        info = {"moves_left": self.remaining, "blocked": blocked}
        if self.closed:
            info["success"] = success
            info["reason"] = "reached the goal" if success else "move limit"
        return self.render(), float(success), success, timeout, info

    def render(self):
        return view(self.grid, self.position, self.facing, self.trail)
