"""Solve a Megaminx, the twelve-sided cousin of the Rubik's Cube, from two photographs."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .geometry import HOME, MOVES, TURNS, undo
from .scene import HEIGHT, WIDTH, render

LIMIT = 300


class Megaminx(gym.Env):
    """A dodecahedron with twelve five-sided faces of eleven stickers, mixed by 40 turns.

    The observation is four photographs of it on a table: from the front and from
    behind, then turned over and the same again. A face is named by the colour of
    its centre, which never moves. Each action is one turn of a face by a fifth or
    two fifths, an index into ``info["moves"]``. It is solved when every face is one colour.

    ``play`` takes several turns and photographs once, which is much quicker than
    stepping: each picture is ray traced.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(MOVES))
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        depth = (options or {}).get("depth", 40)
        if type(depth) is not int or not 1 <= depth <= 200:
            raise ValueError("Use a scramble of 1 to 200 turns")
        while True:
            self.stickers, self.scramble, last = HOME.copy(), [], None
            for _ in range(depth):
                # Never turn the same face twice running; that would shorten the scramble.
                move = int(
                    self.np_random.choice(
                        [i for i, m in enumerate(MOVES) if i // 4 != last]
                    )
                )
                self.stickers = self.stickers[TURNS[move]]
                self.scramble.append(move)
                last = move // 4
            if not self.solved():
                break
        self.turns, self.done = 0, False
        return self.render(), self.info()

    def solved(self):
        faces = self.stickers.reshape(12, 11)
        return bool((faces == faces[:, :1]).all())

    def info(self):
        solved = self.solved()
        return {
            "reason": "solved" if solved else "turn limit" if self.done else "turning",
            "turns": self.turns,
            "moves": MOVES,
            "success": solved,
        }

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset the Megaminx before turning")
        if not self.action_space.contains(action):
            raise ValueError("Unknown turn")
        return self.play([action])

    def play(self, actions):
        """Take turns until solved or out of turns, then photograph the result."""
        solved = late = False
        for action in actions:
            if self.done:
                break
            self.stickers = self.stickers[TURNS[action]]
            self.turns += 1
            solved = self.solved()
            late = not solved and self.turns >= LIMIT
            self.done = solved or late
        return self.render(), float(solved), solved, late, self.info()

    def reference(self):
        """Turns that solve it by undoing the scramble. Models never see this."""
        return undo(self.scramble)

    def render(self):
        return np.asarray(render(self.stickers))


def replay(seed, depth, actions):
    """Replay a scramble and its turns for the authoritative verdict."""
    env = Megaminx()
    frame, info = env.reset(seed=seed, options={"depth": depth})
    if len(actions):
        frame, _, _, _, info = env.play(actions)
    return frame, info
