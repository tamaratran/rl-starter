"""Solve a Mirror cube: every piece is the same silver, and only its shape says where it goes."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from worlds.rubik.geometry import FACES, moves, rotate, split, undo

from .scene import HEIGHT, WIDTH, render

NAMES = moves(3)
LIMIT = 300
# How far each face stands from the turning planes, which sit one unit either side of
# the centre. All six differ, so no two pieces are the same shape.
REACH = {"R": 3.05, "L": 0.95, "U": 2.63, "D": 1.37, "F": 2.21, "B": 1.79}
SLOTS = np.array(
    [
        (x, y, z)
        for x in (-1, 0, 1)
        for y in (-1, 0, 1)
        for z in (-1, 0, 1)
        if x or y or z
    ]
)


def blocks():
    """Opposite corners of every piece of the solved cube, one row of two points each."""
    high = np.array([REACH[f] for f in "RUF"]) + 1
    low = -np.array([REACH[f] for f in "LDB"]) - 1
    near = np.where(SLOTS < 0, low, np.where(SLOTS > 0, 1, -1))
    far = np.where(SLOTS < 0, -1, np.where(SLOTS > 0, high, 1))
    return np.stack([near, far], axis=1).astype(float)


HOME = blocks()
SPINS = np.array(
    [
        [
            rotate(axis, FACES[split(name)[1]][0], split(name)[2])
            for axis in np.eye(3, dtype=int)
        ]
        for name in NAMES
    ]
).transpose(0, 2, 1)  # one rotation matrix per turn


class Mirror(gym.Env):
    """A 3x3x3 cube whose 26 pieces are all one colour and all different sizes.

    Solved, it is a plain silver block. Turning a face carries its pieces to places
    they do not fit, so the cube grows lumpy. The observation is a picture of it on a
    table from the front and from behind. Each action is one face turn, an index into
    ``info["moves"]``. It is solved when it is the smooth block again.

    ``play`` takes several turns and photographs once, which is much quicker than
    stepping: each picture is ray traced.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(NAMES))
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        depth = (options or {}).get("depth", 25)
        if type(depth) is not int or not 1 <= depth <= 100:
            raise ValueError("Use a scramble of 1 to 100 turns")
        faces = [split(name)[1] for name in NAMES]
        while True:
            self.spin = np.tile(np.eye(3, dtype=int), (len(SLOTS), 1, 1))
            self.scramble, last = [], None
            for _ in range(depth):
                # Never turn the same face twice running; that would shorten the scramble.
                move = int(
                    self.np_random.choice([i for i, f in enumerate(faces) if f != last])
                )
                self.turn(move)
                self.scramble.append(move)
                last = faces[move]
            if not self.solved():
                break
        self.turns, self.done = 0, False
        return self.render(), self.info()

    def turn(self, move):
        axis = np.array(FACES[split(NAMES[move])[1]][0])
        held = np.einsum("nij,nj->ni", self.spin, SLOTS) @ axis == 1
        self.spin[held] = SPINS[move] @ self.spin[held]

    def boxes(self):
        """Opposite corners of every piece where it sits now."""
        ends = np.einsum("nij,nkj->nki", self.spin, HOME)
        return np.stack([ends.min(axis=1), ends.max(axis=1)], axis=1)

    def solved(self):
        # A centre spun in place looks the same, so compare shapes, not spins.
        return bool(np.allclose(self.boxes(), HOME))

    def info(self):
        solved = self.solved()
        return {
            "reason": "solved" if solved else "turn limit" if self.done else "turning",
            "turns": self.turns,
            "moves": NAMES,
            "success": solved,
        }

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset the cube before turning")
        if not self.action_space.contains(action):
            raise ValueError("Unknown turn")
        return self.play([action])

    def play(self, actions):
        """Take turns until solved or out of turns, then photograph the result."""
        solved = late = False
        for action in actions:
            if self.done:
                break
            self.turn(int(action))
            self.turns += 1
            solved = self.solved()
            late = not solved and self.turns >= LIMIT
            self.done = solved or late
        return self.render(), float(solved), solved, late, self.info()

    def reference(self):
        """Turns that solve the cube by undoing the scramble. Models never see this."""
        return undo(3, self.scramble)

    def render(self):
        return np.asarray(render(self.boxes()))


def replay(seed, depth, actions):
    """Replay a scramble and its turns for the authoritative verdict."""
    env = Mirror()
    frame, info = env.reset(seed=seed, options={"depth": depth})
    if len(actions):
        frame, _, _, _, info = env.play(actions)
    return frame, info
