"""Tell the fake designer handbags from the real ones in a row of resale listings."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .studio import CATALOGUE, COLOURS, GENUINE, SIDE, label, photograph

MOST = 16  # bags in one row
# How a fake can differ from the genuine bag: first the ways anyone would notice,
# then the ways that take a close look. An empty list means there is no such way.
TELLS = {
    "word": (["VERELLA", "VARELLE", "VERRELE"], ["VERELE", "VERELLF", "VEREILE"]),
    "tracking": ([17], [12, 6]),
    "face": (["sans"], []),
    "city": ([""], ["PAR1S", "PARlS"]),
    "stitches": ([5], [8, 10]),
    "tab": (["point"], []),
    "rivets": ([1], [3]),
    "metal": (["silver"], ["pale gold"]),
    "lock": (["round"], ["round"]),
    "mark": (["down"], []),
    "petals": ([6], [5]),
    "print": ([0.5], [0.25]),
    "thread": (["#d0402f"], []),
}
GROUNDS = ("#7a5a48", "#8c8f94", "#b9ab95", "#55606b", "#9a7b6a", "#6b6f58", "#c9c2b8")


class Bags(gym.Env):
    """A catalogue photo of the genuine Verelle bag, then a row of bags for sale. Which are fake?

    The observation is ``count + 1`` photographs, each 720x720: first the house's own
    catalogue photo, then one of every bag on offer, numbered from 1. Sellers photograph
    on different surfaces, in different light, a little crooked; none of that makes a bag
    fake. A fake differs from the genuine bag in its making: the stamp, the print, the
    stitching, the fittings. The action says for every bag whether it is fake (1) or
    genuine (0). You win by getting every bag right. One step ends the episode.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None, count=8, tells=1, quiet=False):
        if type(count) is not int or not 2 <= count <= MOST:
            raise ValueError(f"Use 2 to {MOST} bags")
        if type(tells) is not int or not 1 <= tells <= 3:
            raise ValueError("Use 1 to 3 tells on each fake")
        self.render_mode, self.count, self.tells, self.quiet = (
            render_mode,
            count,
            tells,
            bool(quiet),
        )
        self.observation_space = spaces.Box(
            0, 255, (count + 1, SIDE, SIDE, 3), dtype=np.uint8
        )
        self.action_space = spaces.MultiBinary(count)
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.season = str(rng.choice(sorted(COLOURS)))
        while True:
            self.fake = rng.random(self.count) < 0.5
            if 0 < self.fake.sum() < self.count:
                break
        ways = [name for name, kinds in TELLS.items() if kinds[self.quiet]]
        self.specs, self.why, shots = (
            [],
            [],
            [
                label(
                    photograph(GENUINE, self.season, CATALOGUE),
                    "Verelle catalogue: the genuine bag",
                )
            ],
        )
        for n in range(self.count):
            spec, why = dict(GENUINE), []
            if self.fake[n]:
                for name in rng.choice(ways, self.tells, replace=False):
                    kinds = TELLS[str(name)][self.quiet]
                    spec[str(name)] = kinds[int(rng.integers(len(kinds)))]
                    why.append(str(name))
            look = {
                "turn": float(rng.uniform(-5, 5)),
                "scale": float(rng.uniform(0.88, 1.0)),
                "x": int(rng.integers(-14, 15)),
                "y": int(rng.integers(6, 30)),
                "droop": float(rng.uniform(0, 18)),
                "ground": str(rng.choice(GROUNDS)),
                "weave": float(rng.uniform(0.5, 1.4)),
                "light": float(rng.uniform(0.88, 1.08)),
                "cast": tuple(float(c) for c in rng.uniform(0.96, 1.04, 3)),
                "grain": int(rng.integers(1 << 30)),
            }
            self.specs.append(spec)
            self.why.append(why)
            shots.append(label(photograph(spec, self.season, look), f"Bag {n + 1}"))
        self.photos = np.stack([np.asarray(shot) for shot in shots])
        self.done, self.called = False, None
        return self.photos, self.info()

    def info(self):
        info = {
            "reason": "looking",
            "bags": self.count,
            "season": self.season,
            "success": False,
        }
        if self.done:
            wrong = int((self.called != self.fake).sum())
            info |= {
                "reason": "every bag right" if not wrong else f"{wrong} wrong",
                "wrong": wrong,
                "fakes": [n + 1 for n in np.flatnonzero(self.fake)],
                "tells": {n + 1: why for n, why in enumerate(self.why) if why},
                "success": not wrong,
            }
        return info

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before judging")
        self.called = np.asarray(action).astype(bool)
        if self.called.shape != (self.count,):
            raise ValueError("Say fake or genuine for every bag")
        self.done = True
        info = self.info()
        return self.photos, float(info["success"]), True, False, info

    def reference(self):
        """Which bags are fake. Models never see this."""
        return self.fake.astype(np.int8)

    def render(self):
        return np.concatenate(list(self.photos[: 1 + min(self.count, 3)]), axis=1)


def replay(seed, count, tells, quiet, fakes):
    """Lay out the same row again and judge a list of bag numbers called fake."""
    env = Bags(count=count, tells=tells, quiet=quiet)
    env.reset(seed=seed)
    called = np.zeros(count, np.int8)
    called[[n - 1 for n in fakes]] = 1
    _, reward, _, _, info = env.step(called)
    return reward, info
