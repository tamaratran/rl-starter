from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .physics import CASES, MAX_SECONDS, integrate, reference, starting_pose, steps
from .render import HEIGHT, WIDTH, draw_frame
from .verifier import Verifier


class DockyardEnv(gym.Env):
    metadata: ClassVar[dict] = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.action_space = spaces.Box(
            np.array([-32, -2, 0.2], dtype=np.float32),
            np.array([32, 2, 2], dtype=np.float32),
        )
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.verifier = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.case = (options or {}).get("case", "straight")
        if self.case not in CASES:
            raise ValueError("Unknown yard scenario")
        self.reference = reference(self.case, self.np_random)
        self.pose = starting_pose(self.reference)
        self.speed = self.steer = self.elapsed = 0.0
        self.calls = 0
        self.verifier = Verifier()
        self.done = False
        return self.render(), self.info()

    def info(self):
        return {
            "reason": self.verifier.reason,
            "calls": self.calls,
            "elapsed": round(self.elapsed, 2),
            "success": self.verifier.reason == "parked",
        }

    def step(self, action):
        if self.verifier is None or self.done:
            raise RuntimeError("Reset before taking another step")
        a = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(a):
            raise ValueError(
                "Steering, speed or duration outside the drive tool limits"
            )
        self.calls += 1
        a = a.copy()
        a[2] = min(a[2], MAX_SECONDS - self.elapsed)
        for t, distance, angle, speed, steer in steps(a, self.speed, self.steer):
            self.speed, self.steer = speed, steer
            prev = self.pose
            self.pose = integrate(prev, distance, angle)
            self.elapsed += t
            self.verifier.update(prev, self.pose, self.speed, t)
            if self.verifier.reason != "driving":
                break
        terminated = self.verifier.reason != "driving"
        truncated = not terminated and self.elapsed >= MAX_SECONDS - 1e-5
        if truncated:
            self.verifier.reason = "time limit"
        self.done = terminated or truncated
        return (
            self.render(),
            float(self.verifier.reason == "parked"),
            terminated,
            truncated,
            self.info(),
        )

    def render(self):
        return np.array(draw_frame(self.pose, self.steer))
