"""Put stills from a real cottage cheese bowl video back in the order they were cooked.

The footage is not in this repository. ``real/clips.json`` holds each video's address, the
times of the stills and which stills must come before which; the video is fetched with
yt-dlp the first time it is needed and the cut stills are kept in a cache folder. The
finer rounds show stills from inside one unbroken take, whose only order is their time.

    python -m worlds.cottagebowl.real          # fetch every clip and check its stills
"""

import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

HERE = Path(__file__).parent / "real"
WIDTH, HEIGHT = 384, 480
VARIANTS = {
    "4-stills": {"stills": 4},
    "6-stills": {"stills": 6},
    "8-stills": {"stills": 8},
    "6-finer": {"stills": 6, "finer": True},
    "8-finer": {"stills": 8, "finer": True},
}
CHANCE = 1 / 24  # a round is redrawn until guessing wins no more often than this
RULES = (
    "These stills were cut from one short video of someone making a bowl with cottage "
    "cheese, and are shown in a shuffled order. The video itself was edited out of order, "
    "so order them by what happened in the kitchen: an ingredient is raw before it is "
    "cooked, cooked before it goes in the dish, and the dish gains toppings one at a time. "
    "Give the stills' numbers from the first thing that happened to the last. Where two "
    "steps could have happened in either order, either is accepted."
)
FINER = (
    "These stills were cut from one unbroken shot in a video of someone making a bowl with "
    "cottage cheese, a fraction of a second apart, and are shown in a shuffled order. "
    "Nothing was edited inside the shot, so order them by how far along the work is: what "
    "has been poured, added or cut so far. Give the stills' numbers from the first moment "
    "to the last. Only one order is right."
)


@lru_cache
def library():
    """Every clip: its address, the times of its stills and the order they must keep."""
    return json.loads((HERE / "clips.json").read_text())


@lru_cache
def earlier(clip):
    """Every pair of stills (first, later) whose order the cooking fixes."""
    names = list(library()[clip]["stills"])
    after = {name: set() for name in names}
    for chain in library()[clip]["before"]:
        for first, later in itertools.pairwise(chain):
            after[first].add(later)
    for middle, first, later in itertools.product(names, repeat=3):  # Warshall's order
        if middle in after[first] and later in after[middle]:
            after[first].add(later)
    return frozenset((first, later) for first in names for later in after[first])


def times(clip):
    """Every still of a clip by name with its time, the takes' stills as ``take.0`` on."""
    spec = library()[clip]
    within = {
        f"{take}.{n}": at
        for take, moments in spec.get("takes", {}).items()
        for n, at in enumerate(moments)
    }
    return {**spec["stills"], **within}


def cache():
    return (
        Path(os.environ.get("WHIM_CLIPS", Path.home() / ".cache" / "whim"))
        / "cottagebowl"
    )


def tool(name, module):
    """The command for a program that is on the path or installed as a Python module."""
    if found := shutil.which(name):
        return [found]
    try:
        __import__(module)
    except ImportError:
        raise RuntimeError(
            f"{name} is needed to fetch the footage: pip install 'whimsical-rl[cottage]'"
        ) from None
    if module == "imageio_ffmpeg":
        return [sys.modules[module].get_ffmpeg_exe()]
    return [sys.executable, "-m", module]


def fetch(clip, folder):
    """Download one video and return its file."""
    target = Path(folder) / f"{clip}.mp4"
    command = [*tool("yt-dlp", "yt_dlp"), "-q", "--no-warnings", "-f", "b"]
    subprocess.run([*command, "-o", str(target), library()[clip]["url"]], check=True)
    return target


def cut(video, at, crop):
    """One still: the frame at a time, cropped to a band of its height and resized."""
    top, bottom = crop
    crop = f"crop=iw:ih*{bottom - top}:0:ih*{top},scale={WIDTH}:{HEIGHT}"
    command = [*tool("ffmpeg", "imageio_ffmpeg"), "-v", "error", "-ss", str(at), "-i"]
    command += [str(video), "-frames:v", "1", "-vf", crop, "-f", "rawvideo"]
    raw = subprocess.run(
        [*command, "-pix_fmt", "rgb24", "-"], check=True, capture_output=True
    )
    return np.frombuffer(raw.stdout, np.uint8).reshape(HEIGHT, WIDTH, 3)


def mark(still):
    """A 64-bit fingerprint of a still's coarse light and dark, as hexadecimal."""
    cells = still.mean(axis=2).reshape(8, HEIGHT // 8, 8, WIDTH // 8).mean(axis=(1, 3))
    bits = (cells > np.median(cells)).ravel()
    return f"{int(''.join('1' if bit else '0' for bit in bits), 2):016x}"


def apart(one, other):
    return (int(one, 16) ^ int(other, 16)).bit_count()


@lru_cache(maxsize=4)
def stills(clip):
    """A clip's stills by name, fetched and cut on first use, then read from the cache."""
    spec = library()[clip]
    kept = cache() / f"{clip}.npz"
    if kept.exists():
        with np.load(kept) as saved:
            if set(saved.files) == set(times(clip)):
                return {name: saved[name] for name in times(clip)}
    with tempfile.TemporaryDirectory() as folder:
        video = fetch(clip, folder)
        found = {name: cut(video, at, spec["crop"]) for name, at in times(clip).items()}
    marks = spec.get("marks", {})
    wrong = [name for name in marks if apart(mark(found[name]), marks[name]) > 12]
    if wrong:
        raise RuntimeError(
            f"The video at {spec['url']} has changed: {wrong} do not match"
        )
    kept.parent.mkdir(parents=True, exist_ok=True)
    # Written under its own name and moved into place, so a write cut short or two at once
    # never leave a broken file where the stills are read from.
    handle, partial = tempfile.mkstemp(".part.npz", f"{clip}.", kept.parent)
    with os.fdopen(handle, "wb") as out:
        np.savez_compressed(out, **found)
    os.replace(partial, kept)
    return found


def ways(names, pairs):
    """How many orders of these stills keep every fixed pair the right way round."""
    held = [
        (names.index(a), names.index(b)) for a, b in pairs if a in names and b in names
    ]
    return sum(
        all(order.index(a) < order.index(b) for a, b in held)
        for order in itertools.permutations(range(len(names)))
    )


def draw(rng, count):
    """The clip and the stills shown, in shown order, drawn so that guessing rarely wins."""
    total = int(np.prod(np.arange(1, count + 1)))
    while True:
        clip = sorted(library())[int(rng.integers(len(library())))]
        names = list(library()[clip]["stills"])
        if len(names) < count:
            continue
        shown = [names[n] for n in rng.permutation(len(names))[:count]]
        if ways(shown, earlier(clip)) <= total * CHANCE:
            return clip, shown


def moments(rng, count):
    """One unbroken take and stills from inside it, in shown order: (clip, names, pairs)."""
    takes = [
        (clip, take)
        for clip in sorted(library())
        for take, at in sorted(library()[clip].get("takes", {}).items())
        if len(at) >= count
    ]
    clip, take = takes[int(rng.integers(len(takes)))]
    length = len(library()[clip]["takes"][take])
    picked = sorted(int(n) for n in rng.permutation(length)[:count])
    names = [f"{take}.{n}" for n in picked]
    shown = [names[n] for n in rng.permutation(count)]
    return clip, shown, frozenset(itertools.combinations(names, 2))


class CottageBowlReal(gym.Env):
    """Look at shuffled stills of a real bowl being made, then give their cooking order."""

    metadata: ClassVar = {"render_modes": ["rgb_array"]}

    def __init__(self, render_mode=None, stills=6, finer=False):
        if type(stills) is not int or not 4 <= stills <= 8:
            raise ValueError("Use 4 to 8 stills")
        self.render_mode = render_mode
        self.count = stills
        self.finer = bool(finer)
        self.observation_space = spaces.Box(
            0, 255, (stills, HEIGHT, WIDTH, 3), np.uint8
        )
        self.action_space = spaces.MultiDiscrete([stills] * stills)
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.finer:
            self.clip, self.shown, pairs = moments(self.np_random, self.count)
        else:
            self.clip, self.shown = draw(self.np_random, self.count)
            pairs = earlier(self.clip)
        pictures = stills(self.clip)
        self.pictures = np.stack([pictures[name] for name in self.shown])
        self.fixed = [
            (self.shown.index(first), self.shown.index(later))
            for first, later in sorted(pairs)
            if first in self.shown and later in self.shown
        ]
        self.verdict = None
        statement = FINER if self.finer else RULES
        return self.pictures, {"statement": statement, "stills": self.count}

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("The order has already been given")
        order = list(action) if isinstance(action, (list, tuple, np.ndarray)) else []
        if len(order) != self.count or any(
            type(n) is not int
            and not isinstance(n, np.integer)
            or n not in range(self.count)
            for n in order
        ):
            raise ValueError(f"Give {self.count} numbers from 0 to {self.count - 1}")
        place = {int(still): n for n, still in enumerate(order)}
        whole = len(place) == self.count  # a still named twice leaves another unplaced
        kept = sum(
            first in place and later in place and place[first] < place[later]
            for first, later in self.fixed
        )
        success = whole and kept == len(self.fixed)
        reason = f"kept {kept} of {len(self.fixed)} fixed pairs"
        if not whole:
            reason = "named a still twice"
        self.verdict = {
            "success": success,
            "reason": "kept the cooking order" if success else reason,
            "share": kept / len(self.fixed),
            "picked": [int(n) for n in order],
            "clip": self.clip,
            "stills": list(self.shown),
        }
        return self.pictures, float(success), True, False, self.verdict

    def render(self):
        return np.concatenate(list(self.pictures), axis=1)


def replay(seed, candidate, **settings):
    """Grade a saved answer on the same stills."""
    env = CottageBowlReal(**settings)
    env.reset(seed=seed)
    return env.step(candidate)[-1]


if __name__ == "__main__":
    for each in library():
        print(each, {name: mark(still) for name, still in stills(each).items()})
