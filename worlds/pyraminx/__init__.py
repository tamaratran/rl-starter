"""Solve a Pyraminx by turning vertex layers and independent tips."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .geometry import HOME, MOVES, TURNS
from .scene import HEIGHT, WIDTH, render

LIMIT = 16
MAX_DEPTH = 8
DEFAULT_DEPTH = 5
GOAL = (
    "Make each of the four triangular faces one solid color in sixteen twists. "
    "U, L, R, B mark the up, left, right and back vertices. The three B labels "
    "are the same vertex on the unfolded net. Uppercase turns the whole vertex "
    "layer, lowercase only its tip. Each twist is 120° clockwise looking from "
    "the named vertex toward the center. A prime reverses it."
)


class Pyraminx(gym.Env):
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 2}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(MOVES))
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        depth = (options or {}).get("depth", DEFAULT_DEPTH)
        if type(depth) is not int or not 1 <= depth <= MAX_DEPTH:
            raise ValueError(f"Use a scramble depth from 1 to {MAX_DEPTH}")
        while True:
            self.stickers = HOME.copy()
            last = None
            for i in range(depth):
                # Start with a full layer. Exclude consecutive twists about the same axis.
                choices = [
                    a
                    for a, move in enumerate(MOVES)
                    if move[0].upper() != last and (i > 0 or move[0].isupper())
                ]
                action = self.np_random.choice(choices)
                self.stickers = self.stickers[TURNS[action]]
                last = MOVES[action][0].upper()
            if not np.all(self.stickers.reshape(4, 9) == self.stickers[::9, None]):
                break
        self.turns = 0
        self.done = False
        return self.render(), self.info()

    def info(self):
        solved = bool(np.all(self.stickers.reshape(4, 9) == self.stickers[::9, None]))
        return {
            "reason": "solved" if solved else "turn limit" if self.done else "turning",
            "turns": self.turns,
            "score": int(solved),
        }

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset the Pyraminx before twisting")
        if not self.action_space.contains(action):
            raise ValueError("Unknown twist")
        self.stickers = self.stickers[TURNS[action]]
        self.turns += 1
        solved = bool(self.info()["score"])
        timeout = not solved and self.turns >= LIMIT
        self.done = solved or timeout
        return self.render(), 1.0 if solved else -0.02, solved, timeout, self.info()

    def render(self):
        return render(self.stickers)


def replay(seed, depth, actions):
    with Pyraminx() as env:
        image, info = env.reset(seed=seed, options={"depth": depth})
        for action in actions:
            image, _, _, _, info = env.step(action)
        return image, info
