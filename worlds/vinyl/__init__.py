"""Name the notes of a slow tune from a close-up photograph of the record's groove."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .photo import FIELD, PITCH, PX, RPM, RULE, photograph

WHITE = [f"{letter}{octave}" for octave in (3, 4) for letter in "CDEFGAB"] + ["C5"]
ALL = [
    f"{name}{octave}"
    for octave in (3, 4)
    for name in ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
] + ["C5"]
MOST = 12  # notes in one tune
NEAR, FAR = 55.0, 84.0  # mm from the spindle: where a 7 inch single's music lies
FLATS = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#"}


def spell(name):
    """A note name as this world writes it, or None: c#4, C♯4 and Db4 are all C#4."""
    if not isinstance(name, str):
        return None
    name = name.strip().upper().replace("♯", "#").replace("♭", "B")
    name = FLATS.get(name[:-1], name[:-1]) + name[-1:]
    return name if name in ALL else None


class Vinyl(gym.Env):
    """One photograph of a 45 rpm record under a macro lens. Which notes does it play?

    The record holds a slow tune, one steady note for each turn, so each groove across
    the 12 mm picture is one note, outermost first, with a silent groove before and
    after. A note's pitch is the groove's speed past the needle divided by the length
    of one wave of the groove; `info` gives the speed of the record and how far the
    first note's groove is from the spindle, and the picture has a millimetre rule.
    The action names every note, as indexes into `info["notes"]`. You win by naming
    every note right. One step ends the episode.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None, count=8, sharps=False):
        if type(count) is not int or not 1 <= count <= MOST:
            raise ValueError(f"Use 1 to {MOST} notes")
        self.render_mode, self.count = render_mode, count
        self.notes = ALL if sharps else WHITE
        self.observation_space = spaces.Box(
            0, 255, (int(FIELD[1] * PX) + RULE, int(FIELD[0] * PX), 3), dtype=np.uint8
        )
        self.action_space = spaces.MultiDiscrete([len(self.notes)] * count)
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.radius = round(float(rng.uniform(NEAR, FAR)), 1)
        while True:  # a tune moves: no note is held for two turns
            self.tune = rng.integers(len(self.notes), size=self.count)
            if (np.diff(self.tune) != 0).all():
                break
        names = [self.notes[n] for n in self.tune]
        grain = int(rng.integers(1 << 30))
        self.picture = np.asarray(photograph(names, self.radius, grain))
        self.done, self.named = False, None
        return self.picture, self.info()

    def info(self):
        info = {
            "reason": "looking",
            "count": self.count,
            "notes": list(self.notes),
            "rpm": RPM,
            "radius_mm": self.radius,
            "groove_pitch_mm": PITCH,
            "success": False,
        }
        if self.done:
            wrong = int((self.named != self.tune).sum())
            info |= {
                "reason": "every note right" if not wrong else f"{wrong} wrong",
                "wrong": wrong,
                "tune": [self.notes[n] for n in self.tune],
                "success": not wrong,
            }
        return info

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before naming the notes")
        named = np.asarray(action)
        if named.shape != (self.count,) or not self.action_space.contains(
            named.astype(np.int64)
        ):
            raise ValueError("Name every note")
        self.named, self.done = named.astype(np.int64), True
        info = self.info()
        return self.picture, float(info["success"]), True, False, info

    def reference(self):
        """The tune. Models never see this."""
        return self.tune.copy()

    def render(self):
        return self.picture


def replay(seed, count, sharps, names):
    """Photograph the same record again and judge a list of note names."""
    env = Vinyl(count=count, sharps=sharps)
    env.reset(seed=seed)
    names = [spell(name) for name in names] if isinstance(names, list) else []
    if len(names) != count or any(name not in env.notes for name in names):
        return 0.0, env.info() | {"reason": f"did not name {count} notes"}
    _, reward, _, _, info = env.step([env.notes.index(name) for name in names])
    return reward, info
