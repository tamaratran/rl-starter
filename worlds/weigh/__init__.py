"""Weigh: one photo of a plate of food from above. How many grams is the food?"""

import json
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image

HERE = Path(__file__).parent
WIDTH, HEIGHT = 640, 480
TOLERANCE = 0.2
MOST = 5000.0


@lru_cache
def book():
    """The plates: photo id, grams on the scale, and what the food was."""
    return json.loads((HERE / "book.json").read_text())


def grade(guess, grams, tolerance=TOLERANCE):
    """Judge a guess in grams. Returns the reward and the verdict."""
    off = round((guess - grams) / grams * 100)
    won = abs(guess - grams) <= tolerance * grams
    side = "right weight" if won else "too heavy" if guess > grams else "too light"
    reason = f"{side}: {guess:g} g against {grams:g} g, {abs(off)}% off"
    verdict = {
        "success": won,
        "reason": reason,
        "guess": guess,
        "grams": grams,
        "off": off,
    }
    return float(won), verdict


class Weigh(gym.Env):
    """One overhead photograph from Nutrition5k of a real plate of cafeteria food.

    The seed picks the plate; seeds 0 to 35 show each of the 36 plates once, and seeds
    0 to 17 run from the lightest plate to nearly the heaviest. The action
    is the weight of the food alone, in grams, without the plate. You win when the guess
    is within 20% of what the scale read. `info["off"]` is the miss in percent. One step
    ends the episode.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.plates = book()["plates"]
        # The book runs light to heavy; each half of the seeds spans the whole range.
        shuffle, count = np.random.default_rng(7).permutation, len(self.plates)
        halves = (np.arange(0, count, 2), np.arange(1, count, 2))
        self.order = np.concatenate([shuffle(half) for half in halves])
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.action_space = spaces.Box(1.0, MOST, (1,), dtype=np.float32)
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is None:
            self.plate = self.plates[int(self.np_random.integers(len(self.plates)))]
        else:
            self.plate = self.plates[self.order[seed % len(self.plates)]]
        self.verdict = None
        return self.render(), self.info()

    def info(self):
        known = {"success": False, "reason": "no guess yet"}
        return known | (self.verdict or {})

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("Call reset before step")
        guess = float(np.asarray(action, dtype=float).reshape(-1)[0])
        if not 1.0 <= guess <= MOST:
            raise ValueError(f"Send a weight from 1 to {MOST:g} grams")
        reward, verdict = grade(guess, self.plate["grams"])
        self.verdict = verdict | {"photo": self.plate["id"], "food": self.plate["food"]}
        return self.render(), reward, True, False, self.info()

    def render(self):
        photo = Image.open(HERE / "photos" / f"{self.plate['id']}.jpg").convert("RGB")
        return np.asarray(photo.resize((WIDTH, HEIGHT)))


def replay(seed, guess):
    """Show the same plate again and judge a weight in grams."""
    env = Weigh()
    env.reset(seed=seed)
    try:
        _, reward, _, _, info = env.step(float(guess))
    except (TypeError, ValueError):
        return 0.0, env.info() | {"reason": "not a weight from 1 to 5000 grams"}
    return reward, info
