"""Find every place where a forger's copy of a painting differs from the original."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image

from .gallery import (
    CORNERS,
    HEIGHT,
    PAINTINGS,
    WAYS,
    WIDTH,
    H,
    W,
    canvas,
    change,
    forge,
    hang,
    shows,
)

MOST = 12  # changes in one copy
SIZES = {"large": (30, 44), "small": (17, 25), "tiny": (10, 14)}  # radius of a change
CLEAR = 22.0  # a change must alter its patch at least this much to count as visible
MARGIN = 12  # a mark this far outside a change still counts as on it


def plan(rng, name, count, size):
    """Where the forger changes the picture and how: patches that show and do not touch."""
    before, spots = canvas(name), []
    low, high = SIZES[size]
    for tries in range(200_000):
        if tries % 2000 == 1999:
            spots = []  # boxed in: start the layout over
        r = int(rng.integers(low, high + 1))
        reach = 3 * r + 2
        spot = {
            "x": int(rng.integers(reach, W - reach)),
            "y": int(rng.integers(reach, H - reach)),
            "r": r,
            "way": str(rng.choice(WAYS)),
        }
        if spot["way"] == "swap":
            turn = rng.uniform(0, 2 * np.pi)
            spot["from"] = [int(2 * r * np.cos(turn)), int(2 * r * np.sin(turn))]
        if any(
            np.hypot(s["x"] - spot["x"], s["y"] - spot["y"])
            < 2 * (s["r"] + r) + 2 * MARGIN
            for s in spots
        ):
            continue
        after = before.copy()
        change(after, spot)
        if shows(before, after, spot) < CLEAR:
            continue
        spots.append(spot)
        if len(spots) == count:
            return spots
    raise RuntimeError("Could not place the changes")


def judge(spots, marks):
    """Which changes the marks found, and how many marks landed on nothing."""
    found, stray = set(), 0
    for x, y in marks:
        # A mark may be on either canvas; both are the same size.
        hit = None
        for cx, cy in CORNERS:
            for n, s in enumerate(spots):
                if np.hypot(x - cx - s["x"], y - cy - s["y"]) <= s["r"] + MARGIN:
                    hit = n
        if hit is None:
            stray += 1
        else:
            found.add(hit)
    return found, stray


class Forgery(gym.Env):
    """An old master painting hangs above a forger's copy. Mark everything the forger changed.

    The observation is one 1060x1526 picture of the gallery wall: the original on top, the
    copy underneath. The copy is the same painting with a few small round patches repainted:
    recoloured, mirrored, enlarged or painted over. It is also a shade different all over,
    as a copy would be, which is not a change. The action is a list of marks, each (x, y) in
    picture pixels, on either canvas. You win by marking every change with no mark on
    anything else. One step ends the episode.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None, changes=5, size="small"):
        if type(changes) is not int or not 1 <= changes <= MOST:
            raise ValueError(f"Use 1 to {MOST} changes")
        if size not in SIZES:
            raise ValueError(f"Use a size from {sorted(SIZES)}")
        self.render_mode, self.changes, self.size = render_mode, changes, size
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        point = spaces.Box(
            np.zeros(2), np.array([WIDTH - 1, HEIGHT - 1]), dtype=np.int64
        )
        self.action_space = spaces.Sequence(point)
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.painting = str(self.np_random.choice(PAINTINGS))
        self.spots = plan(self.np_random, self.painting, self.changes, self.size)
        copy = forge(self.painting, self.spots, self.np_random)
        original = Image.fromarray(canvas(self.painting).astype(np.uint8))
        self.picture = np.asarray(hang(original, copy))
        self.done, self.found, self.stray, self.marks = False, set(), 0, []
        return self.picture, self.info()

    def info(self):
        missed = self.changes - len(self.found)
        won = self.done and not missed and not self.stray
        if not self.done:
            reason = "looking"
        elif won:
            reason = "found every change"
        elif not self.marks:
            reason = "marked nothing"
        else:
            reason = f"missed {missed}, {self.stray} wrong"
        return {
            "reason": reason,
            "painting": self.painting,
            "changes": self.changes,
            "found": len(self.found),
            "wrong": self.stray,
            "success": won,
        }

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before marking")
        self.marks = [(int(x), int(y)) for x, y in action]
        self.found, self.stray = judge(self.spots, self.marks)
        self.done = True
        info = self.info()
        return self.picture, float(info["success"]), True, False, info

    def reference(self):
        """A mark on every change, on the copy. Models never see this."""
        x, y = CORNERS[1]
        return [(x + s["x"], y + s["y"]) for s in self.spots]

    def render(self):
        return self.picture


def replay(seed, changes, size, marks):
    """Hang the same pair again and judge the marks for the authoritative verdict."""
    env = Forgery(changes=changes, size=size)
    env.reset(seed=seed)
    _, reward, _, _, info = env.step(marks)
    return reward, info
