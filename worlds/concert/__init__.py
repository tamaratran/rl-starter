"""Reach a friend on a seeded concert floor before time runs out."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import COLS, HEIGHT, ROWS, WIDTH, render

DIRECTIONS = {"up": (0, -1), "right": (1, 0), "down": (0, 1), "left": (-1, 0)}
PACES = ("walk", "hurry")
MOVES = [(direction, pace) for direction in DIRECTIONS for pace in PACES]


class Concert(gym.Env):
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 3}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(MOVES))
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.reason = "unstarted"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.player = (int(rng.integers(COLS)), ROWS - 1)
        self.friend = (int(rng.integers(2, 7)), int(rng.integers(3, 6)))
        # Leave one viable route on every floor. Its order changes with the seed.
        dx, dy = self.friend[0] - self.player[0], self.friend[1] - self.player[1]
        route = [(int(np.sign(dx)), 0)] * abs(dx) + [(0, -1)] * abs(dy)
        rng.shuffle(route)
        clear = {self.player}
        x, y = self.player
        for sx, sy in route:
            x, y = x + sx, y + sy
            clear.add((x, y))
        self.crowd = {
            (c, r)
            for r in range(ROWS)
            for c in range(COLS)
            if (c, r) not in clear and rng.random() < 0.39
        }
        self.remaining = len(route) + 3
        self.reason = "walking"
        return self.render(), self.info()

    def info(self):
        return {
            "reason": self.reason,
            "remaining": self.remaining,
            "score": int(self.reason == "met friend"),
        }

    def step(self, action):
        if self.reason != "walking":
            raise RuntimeError("Start a new concert before moving")
        if not self.action_space.contains(action):
            raise ValueError("Unknown concert move")
        direction, pace = MOVES[action]
        dx, dy = DIRECTIONS[direction]
        target = self.player[0] + dx, self.player[1] + dy
        occupied = target in self.crowd
        cost = 1 if pace == "hurry" else 2 + int(occupied)
        if cost > self.remaining:
            self.reason = "out of time"
            self.remaining = 0
        else:
            self.remaining -= cost
            if 0 <= target[0] < COLS and 0 <= target[1] < ROWS:
                if occupied and pace == "hurry":
                    self.reason = "knockdown"
                elif occupied:
                    self.crowd.remove(target)
                    self.crowd.add(self.player)
                self.player = target
            if self.player == self.friend:
                self.reason = "met friend"
            elif self.reason == "walking" and not self.remaining:
                self.reason = "out of time"
        terminated = self.reason != "walking"
        reward = float(self.reason == "met friend") if terminated else -0.02 * cost
        if terminated and self.reason != "met friend":
            reward = -1.0
        return self.render(), reward, terminated, False, self.info()

    def render(self):
        return render(self.player, self.friend, self.crowd, self.remaining, self.reason)


def replay(seed, actions):
    """Replay just the starting seed and actions to obtain the authoritative verdict."""
    env = Concert()
    frame, info = env.reset(seed=seed)
    for action in actions:
        frame, _, _, _, info = env.step(action)
    return frame, info
