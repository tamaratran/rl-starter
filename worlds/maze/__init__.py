"""Find a path through a maze drawn in several hundred thousand ASCII characters."""

from collections import deque
from itertools import permutations
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

WALL, OPEN, START, GOAL = "#", " ", "S", "G"
MOVES = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
ROWS, COLS = (
    250,
    400,
)  # cells; the drawing is (2 * ROWS + 1) lines of (2 * COLS + 1) characters
LARGEST = 1000
ORDERS = list(permutations(range(4)))
WINDING = 0.9
RULES = (
    f"The maze is drawn with '{WALL}' for walls and spaces for open floor. "
    f"Walk from {START} to {GOAL}. Submit one letter per step: U up, D down, L left, R right. "
    "Each step moves one character. The walk fails if it enters a wall and wins when it reaches G."
)


def carve(rng, rows, cols):
    """A grid of characters with exactly one route between any two open cells.

    Mostly extends the newest corridor, which makes long winding passages, and
    sometimes branches from an older cell, which adds dead ends along them.
    """
    grid = np.full((2 * rows + 1, 2 * cols + 1), WALL)
    seen = np.zeros((rows, cols), bool)
    first = (int(rng.integers(rows)), int(rng.integers(cols)))
    seen[first] = True
    grid[2 * first[0] + 1, 2 * first[1] + 1] = OPEN
    active = [first]
    steps = list(MOVES.values())
    orders = rng.integers(0, 24, 2 * rows * cols)
    older = rng.random(2 * rows * cols)
    turn = 0
    while active:
        pick = -1 if older[turn] < WINDING else int(older[turn] * 1e6) % len(active)
        r, c = active[pick]
        order = ORDERS[orders[turn]]
        turn += 1
        for index in order:
            dr, dc = steps[index]
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not seen[nr, nc]:
                seen[nr, nc] = True
                grid[2 * nr + 1, 2 * nc + 1] = OPEN
                grid[2 * r + 1 + dr, 2 * c + 1 + dc] = OPEN
                active.append((nr, nc))
                break
        else:
            active[pick] = active[-1]
            active.pop()
    return grid


def distances(grid, origin):
    """Steps from `origin` to every open character, -1 where there is no route."""
    far = np.full(grid.shape, -1, np.int32)
    far[origin] = 0
    queue = deque([origin])
    while queue:
        r, c = queue.popleft()
        for dr, dc in MOVES.values():
            spot = (r + dr, c + dc)
            if grid[spot] != WALL and far[spot] < 0:
                far[spot] = far[r, c] + 1
                queue.append(spot)
    return far


def text(grid):
    return "\n".join("".join(row) for row in grid) + "\n"


def layout(rng, rows, cols):
    """Both views start on the same tile and put the exit at the farthest tile."""
    grid = carve(rng, rows, cols)
    start = (2 * int(rng.integers(rows)) + 1, 2 * int(rng.integers(cols)) + 1)
    far = distances(grid, start)
    row, col = np.unravel_index(int(far.argmax()), far.shape)
    goal = (int(row), int(col))
    grid[start], grid[goal] = START, GOAL
    return grid, start, goal, int(far[goal])


class Maze(gym.Env):
    """One submitted walk per episode, checked step by step against the walls."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None, rows=ROWS, cols=COLS):
        if not (2 <= rows <= LARGEST and 2 <= cols <= LARGEST):
            raise ValueError(f"A maze has 2 to {LARGEST} cells each way")
        self.render_mode = render_mode
        self.rows, self.cols = rows, cols
        size = (2 * rows + 1) * (2 * cols + 2)
        self.observation_space = spaces.Text(
            min_length=size, max_length=size, charset=WALL + OPEN + START + GOAL + "\n"
        )
        self.action_space = spaces.Text(
            min_length=0, max_length=size, charset="".join(MOVES)
        )
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        grid, self.start, self.goal, self.shortest = layout(
            self.np_random, self.rows, self.cols
        )
        self.grid, self.maze = grid, text(grid)
        self.walked, self.verdict = [self.start], None
        info = {
            "statement": RULES,
            "lines": grid.shape[0],
            "width": grid.shape[1],
            "characters": len(self.maze),
        }
        return self.maze, info

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("The walk has already been submitted")
        limit = self.action_space.max_length
        if not isinstance(action, str) or len(action) > limit:
            raise ValueError(f"Submit the walk as text of at most {limit} letters")
        at, reason = self.start, "stopped before the goal"
        for letter in action:
            if letter not in MOVES:
                reason = f"{letter!r} is not a move"
                break
            dr, dc = MOVES[letter]
            ahead = (at[0] + dr, at[1] + dc)
            if self.grid[ahead] == WALL:
                reason = "walked into a wall"
                break
            at = ahead
            self.walked.append(at)
            if at == self.goal:
                reason = "reached the goal"
                break
        success = at == self.goal
        self.verdict = {
            "success": success,
            "reason": reason,
            "steps": len(self.walked) - 1,
            "stopped_at": [at[0], at[1]],
            "shortest": self.shortest,
        }
        return self.maze, float(success), True, False, dict(self.verdict)

    def render(self):
        """One pixel per character: walls dark, the walk in orange, start green, goal red."""
        image = np.where((self.grid == WALL)[..., None], 28, 242).astype(np.uint8)
        image = np.repeat(image, 3, axis=2)
        rows, cols = zip(*self.walked)
        image[rows, cols] = (240, 140, 40)
        for (r, c), colour in ((self.start, (40, 170, 90)), (self.goal, (220, 60, 50))):
            image[max(r - 2, 0) : r + 3, max(c - 2, 0) : c + 3] = colour
        return image
