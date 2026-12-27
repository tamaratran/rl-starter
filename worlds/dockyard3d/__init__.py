"""First-person 3D cab-view and side-mirror Dockyard parking environment."""

from collections.abc import Mapping

import numpy as np
from gymnasium import spaces

from truckpark.env import DockyardEnv
from truckpark.physics import (
    BUSY_RUN,
    BUSY_WALLS,
    BUSY_YARD,
    MAX_SECONDS,
    integrate,
    reference,
    starting_pose,
    steps,
)
from truckpark.verifier import Verifier

from .controls import (
    CONTROLS_TOOL,
    controls_to_drive,
    describe_controls,
    drive_to_controls,
)
from .render import HEIGHT, WIDTH, draw_cab_frame, draw_controls_overlay
from .scene import BUSY

LARGE = {"yard": "busy"}


class Dockyard3DEnv(DockyardEnv):
    """Reverse a tractor-trailer into Receiving Bay 01 using the cab side mirrors.

    Shares the exact kinematics, yard geometry, scenarios, and deterministic
    parking verifier of ``Whim/Dockyard-v0`` while replacing the overhead view
    with a first-person 3D driver's-seat windshield and functional side mirrors.
    """

    def __init__(self, render_mode=None, yard=None):
        super().__init__(render_mode=render_mode)
        if yard not in (None, "busy"):
            raise ValueError('Use yard="busy" or leave it out')
        self.yard = yard
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.gear = "R"
        self.gas = 0.0
        self.brake = 0.0
        self.cmd_steer = 0.0

    def reset(self, *, seed=None, options=None):
        self.gear = "R"
        self.gas = 0.0
        self.brake = 0.0
        self.cmd_steer = 0.0
        frame, info = super().reset(seed=seed, options=options)
        if self.yard is None:
            return frame, info
        # The same draws as the plain yard, then the longer run in to the bay.
        super(DockyardEnv, self).reset(seed=seed)
        self.reference = reference(self.case, self.np_random, BUSY_RUN)
        self.pose = starting_pose(self.reference)
        self.verifier = Verifier(BUSY_WALLS, BUSY_YARD)
        return self.render(), self.info()

    def _normalize_action(self, action):
        if isinstance(action, Mapping):
            ctrl = drive_to_controls(action, default_gear=self.gear)
            drive = controls_to_drive(ctrl)
            return np.asarray(drive, dtype=np.float32), ctrl
        a = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(a):
            raise ValueError(
                "Steering, speed or duration outside the drive tool limits"
            )
        ctrl = drive_to_controls(a, default_gear=self.gear)
        return a.copy(), ctrl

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
            "gear": self.gear,
            "gas": round(self.gas, 2),
            "brake": round(self.brake, 2),
            "cmd_steer": round(self.cmd_steer, 2),
        }

    def step(self, action):
        obs, reward, terminated, truncated, info, _ = self.step_with_trace(action)
        return obs, reward, terminated, truncated, info

    def step_with_trace(self, action):
        """Execute one drive command and also return sub-step poses for smooth 3D playback."""
        if self.verifier is None or self.done:
            raise RuntimeError("Reset before taking another step")
        a, ctrl = self._normalize_action(action)
        self.gear = ctrl["gear"]
        self.gas = ctrl["gas"]
        self.brake = ctrl["brake"]
        self.cmd_steer = ctrl["steer_deg"]
        self.calls += 1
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
            draw_cab_frame(
                self.pose,
                self.steer,
                self.speed,
                self.elapsed,
                gear=self.gear,
                gas=self.gas,
                brake=self.brake,
                cmd_steer=self.cmd_steer,
                surfaces=BUSY if self.yard else None,
            )
        )


__all__ = [
    "CONTROLS_TOOL",
    "HEIGHT",
    "LARGE",
    "WIDTH",
    "Dockyard3DEnv",
    "controls_to_drive",
    "describe_controls",
    "draw_cab_frame",
    "draw_controls_overlay",
    "drive_to_controls",
]
