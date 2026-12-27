"""Roll a marble through a tilting wooden labyrinth, past the holes, into the goal."""

from collections import deque
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import COLS, HEIGHT, ROWS, WIDTH, draw

BALL, HOLE, THICK = 0.2, 0.3, 0.1
PUSH, DRAG, BOUNCE, DT = 6.0, 2.5, 0.2, 0.005
CLOCK = 60.0
SHORT, LONG = 0.1, 2.0
HOLES, GAPS = 9, 3
# Four times the board, with the holes, extra doors and clock grown to match.
LARGE = {"cols": 16, "rows": 12, "holes": 30, "gaps": 12, "clock": 180.0}
STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def carve(rng, cols=COLS, rows=ROWS, gaps=GAPS):
    """A maze on the grid: the set of open doors between neighbouring cells."""
    doors, seen = set(), {(0, 0)}
    trail = [(0, 0)]
    while trail:
        x, y = trail[-1]
        free = [
            (x + dx, y + dy)
            for dx, dy in STEPS
            if 0 <= x + dx < cols
            and 0 <= y + dy < rows
            and (x + dx, y + dy) not in seen
        ]
        if not free:
            trail.pop()
            continue
        cell = free[rng.integers(len(free))]
        doors.add(frozenset(((x, y), cell)))
        seen.add(cell)
        trail.append(cell)
    shut = [
        frozenset(((x, y), (x + dx, y + dy)))
        for x in range(COLS)
        for y in range(ROWS)
        for dx, dy in ((1, 0), (0, 1))
        if x + dx < cols and y + dy < rows
    ]
    shut = [door for door in shut if door not in doors]
    for k in rng.choice(len(shut), gaps, replace=False):
        doors.add(shut[k])
    return doors


def route(doors, start, goal, holes=()):
    """The shortest run of cells from start to goal that steps in no hole."""
    back = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        if cell == goal:
            path = []
            while cell is not None:
                path.append(cell)
                cell = back[cell]
            return path[::-1]
        for dx, dy in STEPS:
            step = (cell[0] + dx, cell[1] + dy)
            door = frozenset((cell, step)) in doors
            if door and step not in back and step not in holes:
                back[step] = cell
                queue.append(step)
    return None


def walls(doors, cols=COLS, rows=ROWS):
    """Every wall as a rectangle (left, top, right, base), the rim included."""
    t = THICK / 2
    bars = [
        (-t, -t, cols + t, t),
        (-t, rows - t, cols + t, rows + t),
        (-t, -t, t, rows + t),
        (cols - t, -t, cols + t, rows + t),
    ]
    for x in range(COLS):
        for y in range(ROWS):
            if x + 1 < cols and frozenset(((x, y), (x + 1, y))) not in doors:
                bars.append((x + 1 - t, y - t, x + 1 + t, y + 1 + t))
            if y + 1 < rows and frozenset(((x, y), (x, y + 1))) not in doors:
                bars.append((x - t, y + 1 - t, x + 1 + t, y + 1 + t))
    return bars


def ticks(seconds):
    """How many physics steps a command of this length runs."""
    return round(float(np.float32(seconds)) / DT)


class Labyrinth(gym.Env):
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        render_mode=None,
        cols=COLS,
        rows=ROWS,
        holes=HOLES,
        gaps=GAPS,
        clock=CLOCK,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.cols, self.rows, self.pits, self.gaps = cols, rows, holes, gaps
        self.limit = clock
        self.action_space = spaces.Box(
            np.array([-1, -1, SHORT], dtype=np.float32),
            np.array([1, 1, LONG], dtype=np.float32),
        )
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.reason = "unstarted"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        cols, rows = self.cols, self.rows
        corners = [(0, 0), (cols - 1, 0), (0, rows - 1), (cols - 1, rows - 1)]
        spare = []
        while len(spare) < self.pits:
            self.doors = carve(rng, cols, rows, self.gaps)
            self.start = corners[rng.integers(4)]
            far = {
                (x, y): len(route(self.doors, self.start, (x, y)))
                for x in range(cols)
                for y in range(rows)
            }
            self.goal = max(far, key=far.get)
            path = set(route(self.doors, self.start, self.goal))
            spare = [cell for cell in far if cell not in path]
        picks = rng.choice(len(spare), self.pits, replace=False)
        self.holes = [spare[k] for k in sorted(picks)]
        self.bars = walls(self.doors, cols, rows)
        self.ball = np.array(self.start, dtype=float) + 0.5
        self.speed = np.zeros(2)
        self.tilt = np.zeros(2)
        self.clock = 0.0
        self.reason = "rolling"
        return self.render(), self.info()

    def info(self):
        return {
            "reason": self.reason,
            "seconds_left": round(self.limit - self.clock, 3),
            "success": self.reason == "reached the goal",
        }

    def state(self):
        return {
            "bars": self.bars,
            "holes": self.holes,
            "goal": self.goal,
            "start": self.start,
            "ball": self.ball,
            "tilt": self.tilt,
            "sunk": self.reason in ("reached the goal", "fell in a hole"),
            "size": (self.cols, self.rows),
        }

    def render(self):
        return np.asarray(draw(self.state()))

    def tick(self):
        self.speed += (PUSH * self.tilt - DRAG * self.speed) * DT
        self.ball += self.speed * DT
        # Only walls within a cell of the marble can touch it; the rest are skipped unread.
        if getattr(self, "_boxed", None) is not self.bars:
            self._boxed, self._boxes = self.bars, np.array(self.bars, dtype=float)
        x, y = self.ball
        b = self._boxes
        close = (
            (b[:, 0] - 1 < x)
            & (x < b[:, 2] + 1)
            & (b[:, 1] - 1 < y)
            & (y < b[:, 3] + 1)
        )
        for k in np.flatnonzero(close):
            left, top, right, base = self.bars[k]
            near = np.clip(self.ball, (left, top), (right, base))
            gap = self.ball - near
            reach = float(np.hypot(*gap))
            if reach >= BALL:
                continue
            if reach < 1e-9:
                gap = self.ball - np.array(((left + right) / 2, (top + base) / 2))
                gap = np.where(np.abs(gap) == np.abs(gap).max(), np.sign(gap), 0.0)
                reach = 1.0
                self.ball = near.copy()
            out = gap / reach
            self.ball = near + out * BALL
            into = float(self.speed @ out)
            if into < 0:
                self.speed -= (1 + BOUNCE) * into * out
        self.clock += DT
        for cell in (self.goal, *self.holes):
            centre = np.array(cell) + 0.5
            if np.hypot(*(self.ball - centre)) < HOLE:
                self.ball = centre
                self.speed = np.zeros(2)
                return "reached the goal" if cell == self.goal else "fell in a hole"
        return "rolling"

    def step(self, action):
        if self.reason != "rolling":
            raise RuntimeError("Reset the board before tilting again")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (3,) or not self.action_space.contains(action):
            raise ValueError(
                f"Send (tilt right, tilt toward you, seconds): tilts from -1 to 1, "
                f"seconds from {SHORT} to {LONG}"
            )
        self.tilt = action[:2].astype(float)
        for _ in range(ticks(action[2])):
            self.reason = self.tick()
            if self.reason != "rolling":
                break
            if self.clock >= self.limit - 1e-9:
                self.reason = "ran out of time"
                break
        done = self.reason != "rolling"
        won = self.reason == "reached the goal"
        return self.render(), float(won), done, False, self.info()


def solve(env, hold=0.1):
    """The reference player, who knows the maze: steer cell by cell along the safe route."""
    path = route(env.doors, env.start, env.goal, set(env.holes))
    sim = Labyrinth(cols=env.cols, rows=env.rows, clock=env.limit)
    sim.reset()
    for key in ("doors", "start", "goal", "holes", "bars"):
        setattr(sim, key, getattr(env, key))
    sim.ball, sim.speed = env.ball.copy(), env.speed.copy()
    sim.render = lambda: None
    actions, at = [], 1
    while sim.reason == "rolling":
        target = np.array(path[at]) + 0.5
        if at + 1 < len(path) and np.hypot(*(sim.ball - target)) < 0.22:
            at += 1
            continue
        tilt = np.clip(2.2 * (target - sim.ball) - 1.0 * sim.speed, -1, 1)
        action = (round(float(tilt[0]), 2), round(float(tilt[1]), 2), hold)
        actions.append(action)
        sim.step(action)
    return actions


def replay(seed, actions, **size):
    """Regrade a saved run from its seed and tilts alone."""
    env = Labyrinth(**size)
    frame, info = env.reset(seed=seed)
    for action in actions:
        if env.reason != "rolling":
            break
        frame, _, _, _, info = env.step(action)
    return frame, info
