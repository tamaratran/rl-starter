"""Park a marble on a star along a tilting one-dimensional track."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class Marble(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(3)  # left, level, right
        self.observation_space = spaces.Box(
            np.array([-1.0, -2.0, -0.65, 0.0], dtype=np.float32),
            np.array([1.0, 2.0, 0.65, 5.0], dtype=np.float32),
        )
        self.done = True
        self.tilt = 0.0

    def observe(self):
        return np.array(
            [self.position, self.speed, self.target, self.still_steps],
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.position = float(self.np_random.uniform(-0.8, 0.8))
        self.target = float(self.np_random.uniform(-0.65, 0.65))
        self.speed = float(self.np_random.uniform(-0.35, 0.35))
        self.tilt = 0.0
        self.still_steps = 0
        self.done = False
        return self.observe(), {}

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset the track before tilting")
        if not self.action_space.contains(action):
            raise ValueError(f"Unknown tilt action: {action}")
        # Board tilt responds with mechanical inertia rather than snapping instantly.
        command = float(int(action) - 1)
        self.tilt = 0.65 * self.tilt + 0.35 * command
        accel = 0.14 * self.tilt
        # Viscous drag plus dry rolling friction / stiction near rest.
        if abs(self.speed) < 0.012 and abs(accel) < 0.025:
            next_speed = 0.0
        else:
            friction = 0.008 * float(np.sign(self.speed)) if self.speed != 0.0 else 0.0
            next_speed = 0.95 * self.speed + accel - friction
        self.speed = float(np.clip(next_speed, -2.0, 2.0))
        self.position = float(np.clip(self.position + 0.1 * self.speed, -1.0, 1.0))
        fell = abs(self.position) >= 1.0
        near = abs(self.position - self.target) < 0.05
        slow = abs(self.speed) < 0.09
        self.still_steps = min(5, self.still_steps + 1) if near and slow else 0
        parked = self.still_steps == 5
        self.done = parked or fell
        return (
            self.observe(),
            float(parked),
            self.done,
            False,
            {
                "objectives": {"parked": parked, "on_track": not fell}
                if self.done
                else {}
            },
        )


def marble_policy(obs):
    position, speed, target, _ = obs
    correction = 3.2 * (target - position) - 2.4 * speed
    if abs(correction) < 0.06:
        return 1
    return 2 if correction > 0 else 0
