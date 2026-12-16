"""Park a marble on a star along a one-dimensional track."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class Marble(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(3)  # left, level, right
        self.observation_space = spaces.Box(
            np.array([-1.0, -2.0, -0.4, 0.0], dtype=np.float32),
            np.array([1.0, 2.0, 0.4, 5.0], dtype=np.float32),
        )
        self.done = True

    def observe(self):
        return np.array([self.position, self.speed, self.target, self.still_steps],
                        dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.position = self.np_random.uniform(-0.8, 0.8)
        self.target = self.np_random.uniform(-0.4, 0.4)
        self.speed = 0.0
        self.still_steps = 0
        self.done = False
        return self.observe(), {}

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset the track before tilting")
        if not self.action_space.contains(action):
            raise ValueError(f"Unknown tilt action: {action}")
        self.speed = 0.94 * self.speed + (int(action) - 1) * 0.1
        self.position = float(np.clip(self.position + 0.1 * self.speed, -1, 1))
        fell = abs(self.position) >= 1
        near = abs(self.position - self.target) < 0.05
        slow = abs(self.speed) < 0.09
        self.still_steps = min(5, self.still_steps + 1) if near and slow else 0
        parked = self.still_steps == 5
        self.done = parked or fell
        return self.observe(), float(parked), self.done, False, {
            "objectives": {"parked": parked, "on_track": not fell} if self.done else {}
        }


def marble_policy(obs):
    position, speed, target, _ = obs
    correction = 3 * (target - position) - 2 * speed
    if abs(correction) < 0.08:
        return 1
    return 2 if correction > 0 else 0
