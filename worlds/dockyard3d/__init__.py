"""First-person 3D cab-view and side-mirror Dockyard parking environment."""

import numpy as np
from gymnasium import spaces

from truckpark.env import DockyardEnv
from truckpark.physics import MAX_SECONDS, integrate, steps

from .render import HEIGHT, WIDTH, draw_cab_frame


class Dockyard3DEnv(DockyardEnv):
    """Reverse a tractor-trailer into Receiving Bay 01 using the cab side mirrors.

    Shares the exact kinematics, yard geometry, scenarios, and deterministic
    parking verifier of ``Whim/Dockyard-v0`` while replacing the overhead view
    with a first-person 3D driver's-seat windshield and functional side mirrors.
    """

    def __init__(self, render_mode=None):
        super().__init__(render_mode=render_mode)
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)

    def pose_dict(self):
        """Return the current 3D vehicle state for the interactive web renderer."""
        return {
            "x": round(self.pose.x, 4),
            "y": round(self.pose.y, 4),
            "cab": round(self.pose.cab, 5),
            "trailer": round(self.pose.trailer, 5),
            "steer": round(self.steer, 2),
            "speed": round(self.speed, 3),
            "elapsed": round(self.elapsed, 3),
        }

    def step_with_trace(self, action):
        """Execute one drive command and also return sub-step poses for smooth 3D playback."""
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
        trace = [self.pose_dict()]
        for t, distance, angle, speed, steer in steps(a, self.speed, self.steer):
            self.speed, self.steer = speed, steer
            prev = self.pose
            self.pose = integrate(prev, distance, angle)
            self.elapsed += t
            self.verifier.update(prev, self.pose, self.speed, t)
            trace.append(self.pose_dict())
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
            trace,
        )

    def render(self):
        return np.asarray(
            draw_cab_frame(self.pose, self.steer, self.speed, self.elapsed)
        )


__all__ = ["HEIGHT", "WIDTH", "Dockyard3DEnv", "draw_cab_frame"]
