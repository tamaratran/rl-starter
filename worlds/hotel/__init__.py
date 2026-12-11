"""Pack everything included in a hotel stay, then check out."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import HEIGHT, ITEMS, WIDTH, render_room

RATES = ("standard", "pantry-included")
ACTIONS = ("leave", "pack")
GOAL = "Pack every item this room's departure card lets you take home at no charge. Leave everything else in the room."


class HotelCheckout(gym.Env):
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.order = ()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.rate = (options or {}).get("rate")
        if self.rate is None:
            self.rate = str(self.np_random.choice(RATES))
        if self.rate not in RATES:
            raise ValueError("Unknown room rate")
        self.order = tuple(
            str(name) for name in self.np_random.permutation(list(ITEMS))
        )
        self.choices = []
        return self.render(), {}

    def included(self, item):
        category = ITEMS[item]
        return category == "Guest gift" or (
            category == "Pantry" and self.rate == "pantry-included"
        )

    def step(self, action):
        if not self.order or len(self.choices) == len(self.order):
            raise RuntimeError("Reset the room before making another decision")
        if not self.action_space.contains(action):
            raise ValueError("Use 0 to leave the item or 1 to pack it")
        item = self.order[len(self.choices)]
        self.choices.append(bool(action))
        correct = self.choices[-1] == self.included(item)
        done = len(self.choices) == len(self.order)
        info = {"item": item}
        if done:
            packed = [item for item, take in zip(self.order, self.choices) if take]
            missed = [
                item
                for item in self.order
                if self.included(item) and item not in packed
            ]
            extra = [item for item in packed if not self.included(item)]
            won = not (extra or missed)
            info.update(
                rate=self.rate,
                packed=packed,
                missed=missed,
                extra=extra,
                score=int(won),
                reason="checked out" if won else "packing error",
            )
        return self.render(), 1.0 if correct else -1.0, done, False, info

    def render(self):
        return render_room(self.rate, self.order, self.choices)
