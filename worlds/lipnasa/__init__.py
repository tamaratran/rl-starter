"""Read a real speaker's lips: a silent close-up of one phrase, to pick from a list or write."""

import json
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageSequence

from worlds.lipread.real import normalize_words, word_accuracy

FPS = 15
LONGEST = 300
SIZE = 400
HERE = Path(__file__).parent / "clips"
VARIANTS = {
    "4-any-length": {"choices": 4, "alike": False},
    "8-same-length": {"choices": 8, "alike": True},
    "12-same-length": {"choices": 12, "alike": True},
    "write": {"write": True},
}
RULES = (
    "This is a close-up of a man answering questions at a news conference, with the sound "
    "removed. The clip holds one phrase of what he said, cut at the pauses on either side, "
    "and the camera follows his face. Every phrase on the list is something he said at that "
    "conference, written without capitals or punctuation; fillers such as 'uh' are left out. "
    "Pick the phrase he says in this clip."
)
WRITE = (
    "This is a close-up of a man answering questions at a news conference, with the sound "
    "removed. The clip holds one phrase of what he said, cut at the pauses on either side, "
    "and the camera follows his face. Write the words he says in this clip, without capitals "
    "or punctuation; leave out fillers such as 'uh'. The score is the share of his words you "
    "get right, in order."
)


@lru_cache
def library():
    """Every clip the world can show: its file, its length and the words said in it."""
    return json.loads((HERE / "clips.json").read_text())


@lru_cache(maxsize=4)
def film(name):
    """The frames of one clip."""
    with Image.open(HERE / name) as moving:
        frames = [np.asarray(f.convert("RGB")) for f in ImageSequence.Iterator(moving)]
    return np.stack(frames)


def candidates(rng, choices, alike):
    """The clips whose phrases are listed, in list order, and which of them is shown."""
    clips = library()
    if alike:
        # Phrases nearest in length to one drawn first, so the clip's length says little.
        centre = int(rng.integers(len(clips)))
        apart = [abs(each["frames"] - clips[centre]["frames"]) for each in clips]
        order = np.lexsort((rng.random(len(clips)), apart))
        listed = [int(n) for n in order[:choices]]
    else:
        listed = [int(n) for n in rng.choice(len(clips), choices, replace=False)]
    listed = [listed[n] for n in rng.permutation(choices)]
    # The clip is drawn after the list is settled, so the list does not point to it.
    return listed, int(rng.integers(choices))


class LipReadNASA(gym.Env):
    """Watch the whole silent clip, then name the phrase the speaker said."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": FPS}

    def __init__(self, render_mode=None, choices=8, alike=True, write=False):
        if type(choices) is not int or not 2 <= choices <= min(16, len(library())):
            raise ValueError("Use 2 to 16 phrases")
        self.render_mode = render_mode
        self.choices, self.alike, self.write = choices, bool(alike), bool(write)
        self.observation_space = spaces.Sequence(
            spaces.Box(0, 255, (SIZE, SIZE, 3), np.uint8), stack=True
        )
        self.action_space = (
            spaces.Text(LONGEST) if self.write else spaces.Discrete(choices)
        )
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        clips = library()
        if self.write:
            listed, self.said = [int(self.np_random.integers(len(clips)))], 0
        else:
            listed, self.said = candidates(self.np_random, self.choices, self.alike)
        self.sentences = [clips[n]["said"] for n in listed]
        self.clip = clips[listed[self.said]]
        self.video = film(self.clip["file"])
        self.verdict = None
        info = {
            "statement": WRITE if self.write else RULES,
            "frames": len(self.video),
            "fps": FPS,
        }
        if not self.write:
            info["sentences"] = list(self.sentences)
        return self.video, info

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("The phrase has already been named")
        if self.write:
            return self.mark(action)
        if isinstance(action, (bool, float)) or not self.action_space.contains(action):
            raise ValueError(f"Name a phrase from 0 to {self.choices - 1}")
        success = int(action) == self.said
        self.verdict = {
            "success": success,
            "reason": "named the phrase" if success else "named another phrase",
            "picked": self.sentences[int(action)],
            "said": self.sentences[self.said],
        }
        return self.video, float(success), True, False, self.verdict

    def mark(self, written):
        """Score written words by how few edits turn them into the words said."""
        if type(written) is not str or not written.strip() or len(written) > LONGEST:
            raise ValueError(f"Write the words as text of at most {LONGEST} characters")
        said = self.clip["said"]
        share = word_accuracy(written, said)
        success = normalize_words(written) == normalize_words(said)
        self.verdict = {
            "success": success,
            "reason": "wrote every word"
            if success
            else f"wrote {share:.0%} of the words",
            "share": share,
            "picked": " ".join(normalize_words(written)),
            "said": said,
        }
        return self.video, share, True, False, self.verdict

    def render(self):
        return self.video[-1]


def replay(seed, candidate, **settings):
    """Grade a saved answer on the same clip and list."""
    env = LipReadNASA(**settings)
    env.reset(seed=seed)
    return env.step(candidate)[-1]
