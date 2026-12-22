"""Geoguesser: one photo taken inside a home. Which country is it in?"""

import json
from functools import lru_cache
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image

HERE = Path(__file__).parent
WIDTH, HEIGHT = 1024, 768
ROOMS = ("living room", "kitchen", "bedroom")


@lru_cache
def book():
    """The photos, and the middle of each country as (latitude, longitude)."""
    return json.loads((HERE / "book.json").read_text())


def km(a, b):
    """Great-circle distance between the middles of two countries."""
    (lat1, lon1), (lat2, lon2) = (map(radians, book()["countries"][c]) for c in (a, b))
    half = sin((lat2 - lat1) / 2) ** 2
    half += cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return round(2 * 6371 * asin(sqrt(half)))


def spell(name):
    """The listed country a typed name means, or None."""
    wanted = "".join(ch for ch in str(name).lower() if ch.isalpha())
    for country in book()["countries"]:
        if "".join(ch for ch in country.lower() if ch.isalpha()) == wanted:
            return country
    return None


class Geoguesser(gym.Env):
    """One photograph from Dollar Street of a room in a real family's home.

    `room` is the living room, the kitchen or the bedroom, and the seed picks the home.
    The action is an index into `info["countries"]`, the 51 countries the photos come
    from. You win by naming the home's country. `info["km"]` is how far the middle of
    the guessed country is from the middle of the right one. One step ends the episode.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None, room="living room"):
        if room not in ROOMS:
            raise ValueError(f"room must be one of {', '.join(ROOMS)}")
        self.render_mode, self.room = render_mode, room
        self.countries = list(book()["countries"])
        self.photos = [p for p in book()["photos"] if p["room"] == room]
        self.order = np.random.default_rng(7).permutation(len(self.photos))
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.action_space = spaces.Discrete(len(self.countries))
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is None:
            self.photo = self.photos[int(self.np_random.integers(len(self.photos)))]
        else:  # seeds 0 to 35 are the 36 homes, each once
            self.photo = self.photos[self.order[seed % len(self.photos)]]
        self.verdict = None
        return self.render(), self.info()

    def info(self):
        known = {
            "room": self.room,
            "countries": self.countries,
            "success": False,
            "reason": "no guess yet",
        }
        return known | (self.verdict or {})

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("Call reset before step")
        if not self.action_space.contains(action):
            raise ValueError("Send the index of one listed country")
        guess, right = self.countries[int(action)], self.photo["country"]
        away = km(guess, right)
        won = guess == right
        self.verdict = {
            "success": won,
            "reason": "right country" if won else f"{away} km away",
            "guess": guess,
            "country": right,
            "km": away,
            "photo": self.photo["id"],
        }
        return self.render(), float(won), True, False, self.info()

    def render(self):
        photo = Image.open(HERE / "photos" / f"{self.photo['id']}.jpg")
        photo.thumbnail((WIDTH, HEIGHT))
        frame = Image.new("RGB", (WIDTH, HEIGHT), "#111111")
        frame.paste(photo, ((WIDTH - photo.width) // 2, (HEIGHT - photo.height) // 2))
        return np.asarray(frame)


def replay(seed, room, name):
    """Show the same photo again and judge a country name."""
    env = Geoguesser(room=room)
    env.reset(seed=seed)
    country = spell(name)
    if country is None:
        return 0.0, env.info() | {"reason": "not a listed country"}
    _, reward, _, _, info = env.step(env.countries.index(country))
    return reward, info
