"""Longword: the longest word you can type with only some of the keys."""

from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from worlds.fonts import sans

ROWS = (10, 9, 7)  # keys in each row of a keyboard, top first
QWERTY = "qwertyuiopasdfghjklzxcvbnm"
LEFT = (5, 5, 5)  # keys the left hand types in each row
RULES = {
    "left hand": "uses only the keys of the left hand",
    "right hand": "uses only the keys of the right hand",
    "top row": "uses only the keys of the top row",
    "alternating hands": "changes hands on every letter, starting with either hand",
}
WIDTH, HEIGHT, KEY = 1200, 440, 100
LETTERS = "abcdefghijklmnopqrstuvwxyz"


@lru_cache
def words():
    """The ENABLE word list: 172,823 lower-case English words."""
    return tuple(Path(__file__).with_name("words.txt").read_text().split())


@lru_cache
def known():
    return frozenset(words())


def fits(word, rule, keys):
    """Whether `word` obeys `rule` on a keyboard whose keys read `keys`, row by row."""
    starts = np.cumsum((0, *ROWS))
    left = {k for s, n in zip(starts, LEFT) for k in keys[s : s + n]}
    if rule == "alternating hands":
        return all((a in left) != (b in left) for a, b in pairwise(word))
    allowed = {
        "left hand": left,
        "right hand": set(keys) - left,
        "top row": set(keys[: ROWS[0]]),
    }[rule]
    return set(word) <= allowed


def longest(rule, keys):
    """Every longest word of the list that obeys the rule."""
    good = [word for word in words() if fits(word, rule, keys)]
    top = max(map(len, good), default=0)
    return [word for word in good if len(word) == top]


class Longword(gym.Env):
    """One picture of a keyboard. What is the longest word its rule lets you type?

    Seed 0 is a QWERTY keyboard; every other seed shuffles the 26 letters over the same
    keys. `rule` is one of `RULES`: the left hand's keys, the right hand's, the top row,
    or changing hands on every letter. The hands split each row after its fifth key, and
    the picture shades the left hand's keys. The action is one word. You win when it is
    in the ENABLE word list, obeys the rule and no word in the list that obeys the rule
    is longer. One step ends the episode.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None, rule="left hand"):
        if rule not in RULES:
            raise ValueError(f"rule must be one of {', '.join(RULES)}")
        self.render_mode, self.rule = render_mode, rule
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.action_space = spaces.Text(min_length=0, max_length=32, charset=LETTERS)
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.keys = QWERTY
        while seed != 0:
            self.keys = "".join(self.np_random.permutation(list(LETTERS)))
            if len(longest(self.rule, self.keys)[0]) >= 6:
                break
        self.best = longest(self.rule, self.keys)
        self.verdict = None
        return self.render(), self.info()

    def info(self):
        rows = np.split(np.array(list(self.keys)), np.cumsum(ROWS)[:-1])
        known = {
            "rule": self.rule,
            "rows": ["".join(row) for row in rows],
            "success": False,
            "reason": "no word yet",
        }
        return known | (self.verdict or {})

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("Call reset before step")
        word = action.strip().lower() if isinstance(action, str) else ""
        top = len(self.best[0])
        if word not in known():
            reason = "not a word in the list"
        elif not fits(word, self.rule, self.keys):
            reason = "breaks the rule"
        elif len(word) < top:
            reason = f"{len(word)} letters, the longest has {top}"
        else:
            reason = "a longest word"
        won = reason == "a longest word"
        self.verdict = {
            "success": won,
            "reason": reason,
            "word": word,
            "longest": self.best,
        }
        return self.render(), float(won), True, False, self.info()

    def render(self):
        image = Image.new("RGB", (WIDTH, HEIGHT), "#f4f1ea")
        draw = ImageDraw.Draw(image)
        start = 0
        for row, (count, left) in enumerate(zip(ROWS, LEFT)):
            for col in range(count):
                x, y = 70 + row * 50 + col * (KEY + 8), 40 + row * (KEY + 8)
                fill = "#cfd8e6" if col < left else "#ffffff"
                box = (x, y, x + KEY, y + KEY)
                draw.rounded_rectangle(box, 14, fill, "#3a3a3a", 3)
                draw.text(
                    (x + KEY / 2, y + KEY / 2),
                    self.keys[start + col].upper(),
                    "#1f1f1f",
                    sans(44, bold=True),
                    anchor="mm",
                )
            start += count
        draw.text((70, 385), f"Rule: {self.rule}", "#1f1f1f", sans(30))
        draw.text(
            (WIDTH - 70, 385), "shaded: left hand", "#5a6577", sans(26), anchor="ra"
        )
        return np.asarray(image)


def replay(seed, rule, word):
    """Deal the same keyboard again and judge one word."""
    env = Longword(rule=rule)
    env.reset(seed=seed)
    _, reward, _, _, info = env.step(word if isinstance(word, str) else "")
    return reward, info
