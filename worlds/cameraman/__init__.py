"""Film six cuts of a fixed dance with a movable virtual camera."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import CUTS, HEIGHT, SHOTS, WIDTH, original, poses, project, render_camera

LOW = [-0.75, -0.35, 0.55]
HIGH = [5.75, 0.35, 1.65]
# Measure displacement as a fraction of the portrait frame diagonal.
TOLERANCE = 0.045


class Cameraman(gym.Env):
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 8}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.action_space = spaces.Box(np.array(LOW), np.array(HIGH), dtype=np.float64)
        self.observation_space = spaces.Box(0, 255, (HEIGHT, 2 * WIDTH, 3), np.uint8)
        self.actions = [None] * SHOTS  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        case = (options or {}).get("case", "studio")
        if case not in {"studio", "reverse-marks"}:
            raise ValueError("Unknown camera setup")
        self.mirrored = case == "reverse-marks"
        self.actions = []
        self.errors = []
        self.camera = np.array([self.np_random.uniform(1.8, 3.2), 0.0, 0.75])
        return self.render(), {}

    @property
    def shot(self):
        return len(self.actions)

    def render(self):
        frame = min(CUTS[self.shot], CUTS[-1] - 1)
        live = render_camera(frame, self.camera, self.mirrored)
        return np.concatenate((original(frame), live), axis=1)

    def step(self, action):
        settings = np.asarray(action, dtype=np.float64)
        if self.shot == SHOTS:
            raise RuntimeError("This take is finished")
        if not self.action_space.contains(settings):
            raise ValueError("Camera settings outside the available range")
        dancer = self.shot
        pixel_scale = np.array([WIDTH, HEIGHT]) / np.hypot(WIDTH, HEIGHT)
        errors = []
        for frame in range(CUTS[dancer], CUTS[dancer + 1]):
            actual = project(dancer, frame, settings, self.mirrored)
            error = np.linalg.norm((actual - poses()[frame]) * pixel_scale, axis=1)
            errors.append(float(error.mean()))
        self.errors.extend(errors)
        self.actions.append(settings.tolist())
        self.camera = settings.copy()
        done = self.shot == SHOTS
        matched = max(self.errors) <= TOLERANCE
        success = done and matched
        info = {
            "score": int(success),
            "calls": self.shot,
            "reason": ("matched framing" if success else "framing differed")
            if done
            else "filming",
            "mean_frame_error": float(np.mean(self.errors)),
            "worst_frame_error": max(self.errors),
        }
        return self.render(), float(success), done, False, info


def replay(trace):
    env = Cameraman()
    frame, _ = env.reset(seed=trace["seed"], options={"case": trace["case"]})
    verdict = {"score": 0, "calls": 0}
    for action in trace["actions"]:
        frame, _, _, _, verdict = env.step([action[k] for k in ("pan", "tilt", "zoom")])
    if env.shot < SHOTS:
        verdict["reason"] = "incomplete"
    return frame, verdict
