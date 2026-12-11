"""A tethered EVA around a station in a local two-dimensional flight plane."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import COLS, HEIGHT, ROWS, WIDTH, observe

ACTIONS = ("coast", "left", "right", "up", "down", "brake", "latch")
PULSES = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
OXYGEN = 32
GOAL = "Repair the amber-marked panel, then latch to the airlock before oxygen runs out. Counter thrust or brake to stop before latching. A coast keeps the current velocity. Stay inside the tether envelope."


class Spacewalk(gym.Env):
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.reason = "unstarted"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        x = int(rng.integers(1, 4))
        px = int(rng.integers(COLS - 4, COLS - 1))
        if rng.integers(2):
            x, px = px, x
        self.airlock = (x, int(rng.integers(1, ROWS - 1)))
        self.panel = (px, int(rng.integers(1, ROWS - 1)))
        self.position = self.airlock
        self.velocity = (0, 0)
        self.oxygen = OXYGEN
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
            "repaired": self.repaired,
            "score": int(self.reason == "back inside"),
        }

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
            vx = vy = 0
        elif action < len(PULSES):
            ax, ay = PULSES[action]
            vx = max(-1, min(1, vx + ax))
            vy = max(-1, min(1, vy + ay))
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
        else:
            self.position = x, y
            if name == "latch" and self.position == target and self.velocity == (0, 0):
                if self.repaired:
                    self.reason = "back inside"
                    reward = 3.0
                else:
                    self.repaired = True
                    reward = 1.5
            if self.reason == "on EVA" and self.oxygen == 0:
                self.reason = "out of oxygen"
                reward = -2.0
        return self.render(), reward, self.reason != "on EVA", False, self.info()

    def render(self):
        return observe(self)
