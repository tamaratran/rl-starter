"""Follow a painted line past the holes on a tilting board, with a marble that keeps rolling."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import BALL, COLS, DT, LONG, ROWS, SHORT, THICK, carve, route, ticks

HOLE = 0.27
PUSH, DRAG, BOUNCE = 6.0, 0.15, 0.35
CLOCK = 45.0
LENGTHS = {"short": 9, "long": 15}  # cells the line runs through
BEND, STEP = 0.4, 0.02  # corner radius and spacing of the points along the line
NEAR, AHEAD = (
    0.45,
    0.75,
)  # how close to the line counts, and how far ahead it may be joined
OFFSET = (0.5, 0.66)  # a hole's centre sits this far from the line
SPACING = 1.15  # one hole for about this much line
TRAIL, GHOSTS = 0.1, 8  # the marble's last places, this many seconds apart
KEPT = 0.5  # the share of spare walls left standing


def trace(cells):
    """The line through the cells' centres with rounded corners, as evenly spaced points."""
    pts = [np.array(c, dtype=float) + 0.5 for c in cells]
    out = [pts[0]]
    for a, b, c in zip(pts, pts[1:], pts[2:], strict=False):
        into, away = b - a, c - b
        if np.allclose(into, away):
            out.append(b)
            continue
        centre = b - into * BEND + away * BEND
        start = np.arctan2(*(b - into * BEND - centre)[::-1])
        turn = np.sign(into[0] * away[1] - into[1] * away[0]) * np.pi / 2
        for k in np.linspace(0, 1, 12):
            angle = start + turn * k
            out.append(centre + BEND * np.array((np.cos(angle), np.sin(angle))))
    out.append(pts[-1])
    out = np.array(out)
    run = np.concatenate(([0], np.cumsum(np.hypot(*np.diff(out, axis=0).T))))
    marks = np.arange(0, run[-1], STEP)
    return np.stack([np.interp(marks, run, out[:, k]) for k in (0, 1)], axis=1)


def bars(doors, cells, holes, rng):
    """The rim, and a few of the maze's walls that neither cross the line nor cover a hole."""
    t = THICK / 2
    rim = [
        (-t, -t, COLS + t, t),
        (-t, ROWS - t, COLS + t, ROWS + t),
        (-t, -t, t, ROWS + t),
        (COLS - t, -t, COLS + t, ROWS + t),
    ]
    on, spare = set(cells), []
    for x in range(COLS):
        for y in range(ROWS):
            for dx, dy in ((1, 0), (0, 1)):
                other = (x + dx, y + dy)
                if other[0] >= COLS or other[1] >= ROWS:
                    continue
                if frozenset(((x, y), other)) in doors or not {(x, y), other} & on:
                    continue
                bar = (
                    (x + 1 - t, y + t, x + 1 + t, y + 1 - t)
                    if dx
                    else (x + t, y + 1 - t, x + 1 - t, y + 1 + t)
                )
                near = np.clip(holes, bar[:2], bar[2:]) if len(holes) else holes
                if len(holes) and np.hypot(*(holes - near).T).min() < HOLE + 0.08:
                    continue
                spare.append(bar)
    keep = rng.random(len(spare)) < KEPT
    return rim + [bar for bar, k in zip(spare, keep, strict=True) if k]


class LabyrinthLine(gym.Env):
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, render_mode=None, length="long"):
        super().__init__()
        from .look import HEIGHT, WIDTH

        self.render_mode = render_mode
        self.cells = LENGTHS[length]
        self.action_space = spaces.Box(
            np.array([-1, -1, SHORT], dtype=np.float32),
            np.array([1, 1, LONG], dtype=np.float32),
        )
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.reason = "unstarted"

    def lay(self, rng):
        """One board: a line of the asked length, holes beside it and a few walls."""
        corners = [(0, 0), (COLS - 1, 0), (0, ROWS - 1), (COLS - 1, ROWS - 1)]
        while True:
            doors = carve(rng)
            start = corners[rng.integers(4)]
            ends = [
                path
                for x in range(COLS)
                for y in range(ROWS)
                if len(path := route(doors, start, (x, y))) == self.cells
            ]
            if not ends:
                continue
            cells = ends[rng.integers(len(ends))]
            line = trace(cells)
            want = round(len(line) * STEP / SPACING)
            holes = np.zeros((0, 2))
            for _ in range(400):
                if len(holes) == want:
                    break
                k = rng.integers(len(line) - 1)
                along = line[k + 1] - line[k]
                side = np.array((-along[1], along[0])) / np.hypot(*along)
                spot = line[k] + side * rng.choice((-1, 1)) * rng.uniform(*OFFSET)
                if not (0.4 < spot[0] < COLS - 0.4 and 0.4 < spot[1] < ROWS - 0.4):
                    continue
                if np.hypot(*(line - spot).T).min() < OFFSET[0] - 1e-9:
                    continue
                if (
                    np.hypot(*(line[0] - spot)) < 0.9
                    or np.hypot(*(line[-1] - spot)) < 0.8
                ):
                    continue
                if len(holes) and np.hypot(*(holes - spot).T).min() < 2 * HOLE + 0.25:
                    continue
                holes = np.vstack((holes, spot))
            if len(holes) == want:
                return doors, cells, line, holes

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        doors, cells, self.line, self.holes = self.lay(rng)
        self.bars = bars(doors, cells, self.holes, rng)
        self.goal = self.line[-1].copy()
        self.ball = self.line[0].copy()
        self.speed = np.zeros(2)
        self.tilt = np.zeros(2)
        self.clock, self.reached = 0.0, 0
        self.trail = []
        self.reason = "rolling"
        return self.render(), self.info()

    @property
    def progress(self):
        """The share of the line followed so far."""
        return round(self.reached / (len(self.line) - 1), 4)

    def info(self):
        return {
            "reason": self.reason,
            "seconds_left": round(CLOCK - self.clock, 3),
            "progress": self.progress,
            "success": self.reason == "reached the goal",
        }

    def state(self):
        return {
            "bars": self.bars,
            "holes": self.holes,
            "line": self.line,
            "goal": self.goal,
            "ball": self.ball,
            "tilt": self.tilt,
            "trail": self.trail[-GHOSTS:],
            "sunk": self.reason
            in ("reached the goal", "fell in a hole", "left the line for the goal"),
        }

    def render(self):
        from .look import draw

        return np.asarray(draw(self.state()))

    def tick(self):
        self.speed += (PUSH * self.tilt - DRAG * self.speed) * DT
        self.ball += self.speed * DT
        for left, top, right, base in self.bars:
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
        ahead = self.line[self.reached : self.reached + round(AHEAD / STEP) + 1]
        gaps = np.hypot(*(ahead - self.ball).T)
        if gaps.min() < NEAR:
            self.reached += int(gaps.argmin())
        if len(self.holes) and np.hypot(*(self.holes - self.ball).T).min() < HOLE:
            hole = self.holes[np.hypot(*(self.holes - self.ball).T).argmin()]
            self.ball, self.speed = hole.copy(), np.zeros(2)
            return "fell in a hole"
        if np.hypot(*(self.goal - self.ball)) < HOLE:
            self.ball, self.speed = self.goal.copy(), np.zeros(2)
            if self.reached >= len(self.line) - 1 - round(AHEAD / STEP):
                self.reached = len(self.line) - 1
                return "reached the goal"
            return "left the line for the goal"
        return "rolling"

    def roll(self, tilt, count):
        """Hold a tilt for a number of ticks, stopping early if the round ends."""
        self.tilt = np.asarray(tilt, dtype=np.float32).astype(float)
        every = round(TRAIL / DT)
        for _ in range(count):
            if self.reason != "rolling":
                break
            if round(self.clock / DT) % every == 0:
                self.trail.append(self.ball.copy())
            self.reason = self.tick()
            if self.reason == "rolling" and self.clock >= CLOCK - 1e-9:
                self.reason = "ran out of time"

    def step(self, action):
        if self.reason != "rolling":
            raise RuntimeError("Reset the board before tilting again")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (3,) or not self.action_space.contains(action):
            raise ValueError(
                f"Send (tilt right, tilt toward you, seconds): tilts from -1 to 1, "
                f"seconds from {SHORT} to {LONG}"
            )
        self.roll(action[:2], ticks(action[2]))
        done = self.reason != "rolling"
        return self.render(), self.progress if done else 0.0, done, False, self.info()


def solve(env, hold=0.1, pace=0.9, look=0.3):
    """The reference player, who knows the board: chase a point a little ahead on the line."""
    sim = LabyrinthLine()
    sim.reason, sim.clock, sim.reached, sim.trail = "rolling", 0.0, 0, []
    for key in ("line", "holes", "bars", "goal"):
        setattr(sim, key, getattr(env, key))
    sim.ball, sim.speed, sim.tilt = env.ball.copy(), env.speed.copy(), np.zeros(2)
    sim.render = lambda: None
    actions = []
    while sim.reason == "rolling":
        gaps = np.hypot(*(sim.line[sim.reached :] - sim.ball).T)
        at = sim.reached + int(gaps[: round(AHEAD / STEP)].argmin())
        target = sim.line[min(at + round(look / STEP), len(sim.line) - 1)]
        want = target - sim.ball
        want = want / max(np.hypot(*want), 1e-9) * min(pace, 4 * np.hypot(*want))
        tilt = np.clip(5 * (want - sim.speed) / PUSH, -1, 1)
        action = (round(float(tilt[0]), 2), round(float(tilt[1]), 2), hold)
        actions.append(action)
        sim.step(action)
    return actions


def replay(seed, actions, length="long"):
    """Regrade a saved run from its seed and tilts alone."""
    env = LabyrinthLine(length=length)
    _, info = env.reset(seed=seed)
    picture, env.render = env.render, lambda: None
    for action in actions:
        if env.reason != "rolling":
            break
        *_, info = env.step(action)
    return picture(), info
