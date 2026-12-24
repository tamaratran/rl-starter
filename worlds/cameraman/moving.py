"""Film six cuts of a real dance with a camera that keeps moving, as the real one did."""

from functools import lru_cache
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import CUTS, HEIGHT, MARKS, SHOTS, WIDTH, original, poses, render_camera

KEYS = 7  # camera settings per cut, evenly spaced; the camera glides between them
LOW = [-0.75, -0.6, 0.35]
HIGH = [5.75, 0.6, 1.75]
# A recording this far from the real video, as a share of the frame diagonal, scores 0.
WORST = 0.10
DIAGONAL = np.array([WIDTH, HEIGHT]) / np.hypot(WIDTH, HEIGHT)


def steady(values, width=5):
    """A running median, so one mistracked frame does not jerk the camera."""
    half = width // 2
    return np.array(
        [
            np.median(values[max(0, i - half) : i + half + 1], axis=0)
            for i in range(len(values))
        ]
    )


@lru_cache(maxsize=12)
def real_camera(shot, mirrored=False):
    """Where the real camera pointed and how close it was, on every frame of a cut.

    Read from the lead dancer in the footage: the middle of her torso is where the
    camera points, and her torso height in the picture is how far it has pushed in.
    """
    track = poses()[CUTS[shot] : CUTS[shot + 1]]
    center = steady(track[:, [1, 2, 7, 8]].mean(axis=1))
    torso = track[:, 7:9, 1].mean(axis=1) - track[:, 1:3, 1].mean(axis=1)
    zoom = steady(torso) / 0.21
    mark = 5 - MARKS[shot] if mirrored else MARKS[shot]
    aim = np.array([mark, 0.0]) - (center - 0.5) / zoom[:, None]
    return np.column_stack([aim, zoom])


def stand(dancer, frame, mirrored):
    """A dancer's joints on the stage once the real camera's own movement is taken out."""
    start, end = CUTS[dancer : dancer + 2]
    sample = (frame - start) % (end - start)
    camera = real_camera(dancer, mirrored)[sample]
    return (poses()[start + sample] - 0.5) / camera[2] + camera[:2]


def moments(shot):
    """The frames of a cut at which the camera is set."""
    return np.round(np.linspace(CUTS[shot], CUTS[shot + 1] - 1, KEYS)).astype(int)


def glide(shot, keys):
    """The camera on every frame of a cut, moving in straight lines between its settings."""
    keys = np.asarray(keys, dtype=np.float64)
    frames = np.arange(CUTS[shot], CUTS[shot + 1])
    return np.column_stack(
        [np.interp(frames, moments(shot), keys[:, axis]) for axis in range(3)]
    )


def view(frame, camera, mirrored=False):
    return render_camera(frame, np.asarray(camera), mirrored, stand=stand)


def differences(shot, keys, mirrored):
    """How far the recording is from the real video on each frame of a cut."""
    errors = []
    for frame, camera in zip(range(CUTS[shot], CUTS[shot + 1]), glide(shot, keys)):
        filmed = (stand(shot, frame, mirrored) - camera[:2]) * camera[2] + 0.5
        gap = np.linalg.norm((filmed - poses()[frame]) * DIAGONAL, axis=1)
        errors.append(float(gap.mean()))
    return errors


class CameramanMoving(gym.Env):
    """Each action films one cut: KEYS rows of [pan, tilt, zoom], first frame to last.

    The observation for a cut is two rows of KEYS pictures: the real video above, and
    below it what the camera sees in the 3D office at the same moments.
    """

    differences = staticmethod(differences)
    view = staticmethod(view)

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 8}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        low, high = np.tile(LOW, (KEYS, 1)), np.tile(HIGH, (KEYS, 1))
        self.action_space = spaces.Box(low, high, dtype=np.float64)
        self.observation_space = spaces.Box(
            0, 255, (2 * HEIGHT, KEYS * WIDTH, 3), np.uint8
        )
        self.actions = [None] * SHOTS  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        case = (options or {}).get("case", "studio")
        if case not in {"studio", "reverse-marks"}:
            raise ValueError("Unknown camera setup")
        self.mirrored = case == "reverse-marks"
        self.actions = []
        self.errors = []
        start = [self.np_random.uniform(1.8, 3.2), 0.0, 0.75]
        self.camera = np.tile(start, (KEYS, 1))
        return self.render(), {}

    @property
    def shot(self):
        return len(self.actions)

    def render(self):
        shot = min(self.shot, SHOTS - 1)
        real = [np.asarray(original(frame)) for frame in moments(shot)]
        seen = [
            np.asarray(self.view(frame, camera, self.mirrored))
            for frame, camera in zip(moments(shot), self.camera)
        ]
        return np.concatenate(
            (np.concatenate(real, axis=1), np.concatenate(seen, axis=1))
        )

    def step(self, action):
        keys = np.asarray(action, dtype=np.float64)
        if self.shot == SHOTS:
            raise RuntimeError("This take is finished")
        if not self.action_space.contains(keys):
            raise ValueError("Camera settings outside the available range")
        self.errors.extend(self.differences(self.shot, keys, self.mirrored))
        self.actions.append(keys.tolist())
        self.camera = keys.copy()
        done = self.shot == SHOTS
        difference = float(np.mean(self.errors))
        closeness = np.clip(1 - np.asarray(self.errors) / WORST, 0, 1)
        score = float(closeness.mean()) if done else 0.0
        info = {
            "score": score,
            "calls": self.shot,
            "reason": f"{score:.0%} like the real video" if done else "filming",
            "difference": difference,
            "worst_frame_difference": max(self.errors),
        }
        return self.render(), score, done, False, info


def replay(trace):
    env = CameramanMoving()
    frame, _ = env.reset(seed=trace["seed"], options={"case": trace["case"]})
    verdict = {"score": 0.0, "calls": 0}
    for action in trace["actions"]:
        frame, _, _, _, verdict = env.step(action)
    if env.shot < SHOTS:
        verdict = verdict | {"score": 0.0, "reason": "incomplete"}
    return frame, verdict
