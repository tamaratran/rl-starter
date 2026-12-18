"""A tethered EVA around a station in a local two-dimensional flight plane."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import COLS, HEIGHT, ROWS, WIDTH, observe

ACTIONS = ("coast", "left", "right", "up", "down", "brake", "latch")
PULSES = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
OXYGEN = 28
PROPELLANT = 14
MAX_SPEED = 2
GOAL = (
    "Repair the amber-marked panel, then latch to the airlock before oxygen runs out. "
    "Avoid red station truss hazards, manage momentum (up to 2 cells/tick) and limited "
    "nitrogen propellant, and come to a full stop before latching. Stay inside the tether envelope."
)


class Spacewalk(gym.Env):
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.reason = "unstarted"
        self.obstacles = ()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        x = int(rng.integers(1, 4))
        px = int(rng.integers(COLS - 4, COLS - 1))
        if rng.integers(2):
            x, px = px, x
        self.airlock = (x, int(rng.integers(1, ROWS - 1)))
        self.panel = (px, int(rng.integers(1, ROWS - 1)))
        # Place two staggered station truss barriers between airlock and panel,
        # forcing an S-curve route while keeping clear bypass corridors.
        lo_x, hi_x = sorted((self.airlock[0], self.panel[0]))
        span = hi_x - lo_x
        if span >= 4:
            col1 = lo_x + span // 3
            col2 = lo_x + (2 * span) // 3
            if col2 == col1:
                col2 = min(hi_x - 1, col1 + 1)
            gap1 = int(rng.integers(1, ROWS - 1))
            gap2 = 1 if gap1 >= ROWS // 2 else ROWS - 2
            pts = []
            for cx, gap in ((col1, gap1), (col2, gap2)):
                rows = [
                    r
                    for r in range(1, ROWS - 1)
                    if r != gap and (cx, r) not in (self.airlock, self.panel)
                ]
                rows.sort(key=lambda r: abs(r - (ROWS - 1) / 2))
                pts.extend((cx, r) for r in rows[:3])
            self.obstacles = tuple(sorted(set(pts)))
        else:
            mid_x = (lo_x + hi_x) // 2
            gap_row = int(rng.integers(1, ROWS - 1))
            rows = [
                r
                for r in range(1, ROWS - 1)
                if r != gap_row and (mid_x, r) not in (self.airlock, self.panel)
            ]
            self.obstacles = tuple(sorted((mid_x, r) for r in rows[:3]))
        self.position = self.airlock
        self.velocity = (0, 0)
        self.oxygen = OXYGEN
        self.propellant = PROPELLANT
        self.repaired = False
        self.reason = "on EVA"
        return self.render(), self.info()

    @property
    def target(self):
        return self.airlock if self.repaired else self.panel

    def info(self):
        return {
            "reason": self.reason,
            "oxygen": self.oxygen,
            "propellant": self.propellant,
            "repaired": self.repaired,
            "score": int(self.reason == "back inside"),
        }

    def _path_hits_obstacle(self, start, end):
        if not self.obstacles:
            return False
        obs_set = set(self.obstacles)
        x0, y0 = start
        x1, y1 = end
        if (x1, y1) in obs_set:
            return True
        steps = max(abs(x1 - x0), abs(y1 - y0))
        if steps <= 1:
            return False
        for k in range(1, steps):
            fx = x0 + (x1 - x0) * k / steps
            fy = y0 + (y1 - y0) * k / steps
            for ix in {int(np.floor(fx)), int(np.ceil(fx))}:
                for iy in {int(np.floor(fy)), int(np.ceil(fy))}:
                    if (ix, iy) in obs_set:
                        return True
        return False

    def step(self, action):
        if self.reason != "on EVA":
            raise RuntimeError("Reset before taking another EVA action")
        if not self.action_space.contains(action):
            raise ValueError("Unknown EVA control")
        old = self.position
        target = self.target
        name = ACTIONS[action]
        vx, vy = self.velocity
        if name == "brake":
            # Retro-burn reduces each nonzero axis by 1 unit (costs 1 N2 per axis damped).
            if vx != 0 and self.propellant > 0:
                vx -= int(np.sign(vx))
                self.propellant -= 1
            if vy != 0 and self.propellant > 0:
                vy -= int(np.sign(vy))
                self.propellant -= 1
        elif 0 < action < len(PULSES) and self.propellant > 0:
            ax, ay = PULSES[action]
            nvx = max(-MAX_SPEED, min(MAX_SPEED, vx + ax))
            nvy = max(-MAX_SPEED, min(MAX_SPEED, vy + ay))
            if (nvx, nvy) != (vx, vy):
                self.propellant -= 1
            vx, vy = nvx, nvy
        self.velocity = vx, vy
        x, y = old[0] + vx, old[1] + vy
        self.oxygen -= 1
        old_distance = abs(old[0] - target[0]) + abs(old[1] - target[1])
        new_distance = abs(x - target[0]) + abs(y - target[1])
        reward = -0.05 + 0.18 * (old_distance - new_distance)
        if not (0 <= x < COLS and 0 <= y < ROWS):
            self.reason = "safety reel tripped"
            self.velocity = (0, 0)
            reward = -2.0
        elif self._path_hits_obstacle(old, (x, y)):
            self.position = x, y
            self.reason = "hull impact"
            self.velocity = (0, 0)
            reward = -2.0
        else:
            self.position = x, y
            if name == "latch" and self.position == target and self.velocity == (0, 0):
                if self.repaired:
                    self.reason = "back inside"
                    reward = 3.0
                else:
                    self.repaired = True
                    reward = 1.5
            if self.oxygen == 0:
                self.reason = "out of oxygen"
                reward = -2.0
        return self.render(), reward, self.reason != "on EVA", False, self.info()

    def render(self):
        return observe(self)
