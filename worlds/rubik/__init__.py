"""Solve a fully scrambled Rubik's Cube from two photographs of it."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .geometry import home, moves, turns, undo
from .scene import HEIGHT, WIDTH, render

SCRAMBLE = {3: 25, 4: 40}
LIMIT = 300


class Rubik(gym.Env):
    """A 3x3x3 cube (or 4x4x4 with ``size=4``) mixed by 25 (or 40) random turns.

    The observation is a picture of the cube on a table from the front and from
    behind. Each action is one turn, an index into ``info["moves"]``. The cube is
    solved when every face is one colour.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None, size=3):
        if size not in SCRAMBLE:
            raise ValueError("Use a cube with 3 or 4 layers")
        self.render_mode, self.size = render_mode, size
        self.names, self.table = moves(size), turns(size)
        self.action_space = spaces.Discrete(len(self.names))
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        depth = (options or {}).get("depth", SCRAMBLE[self.size])
        if type(depth) is not int or not 1 <= depth <= 100:
            raise ValueError("Use a scramble of 1 to 100 turns")
        while True:
            self.stickers, self.scramble, last = home(self.size), [], None
            for _ in range(depth):
                # Never turn the same face twice running; that would shorten the scramble.
                options_ = [i for i, n in enumerate(self.names) if n[0] != last]
                move = int(self.np_random.choice(options_))
                self.stickers = self.stickers[self.table[move]]
                self.scramble.append(move)
                last = self.names[move][0]
            if not self.solved():
                break
        self.turns, self.done = 0, False
        return self.render(), self.info()

    def solved(self):
        faces = self.stickers.reshape(6, -1)
        return bool((faces == faces[:, :1]).all())

    def info(self):
        solved = self.solved()
        return {
            "reason": "solved" if solved else "turn limit" if self.done else "turning",
            "turns": self.turns,
            "moves": self.names,
            "success": solved,
        }

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset the cube before turning")
        if not self.action_space.contains(action):
            raise ValueError("Unknown turn")
        self.stickers = self.stickers[self.table[action]]
        self.turns += 1
        solved = self.solved()
        late = not solved and self.turns >= LIMIT
        self.done = solved or late
        return self.render(), float(solved), solved, late, self.info()

    def reference(self):
        """Turns that solve the cube by undoing the scramble. Models never see this."""
        return undo(self.size, self.scramble)

    def render(self):
        return np.asarray(render(self.stickers, self.size))


def replay(seed, size, depth, actions):
    """Replay a scramble and its turns for the authoritative verdict."""
    env = Rubik(size=size)
    frame, info = env.reset(seed=seed, options={"depth": depth})
    for action in actions:
        if env.done:
            break
        frame, _, _, _, info = env.step(action)
    return frame, info
