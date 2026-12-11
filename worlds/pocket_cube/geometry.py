"""Sticker permutations for physical quarter-turns on a fixed 2×2 cube."""

import numpy as np

# Each face viewed from outside: outward normal, screen-right, screen-down.
FACES = {
    "U": ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
    "L": ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "F": ((0, 0, 1), (1, 0, 0), (0, -1, 0)),
    "R": ((1, 0, 0), (0, 0, -1), (0, -1, 0)),
    "B": ((0, 0, -1), (-1, 0, 0), (0, -1, 0)),
    "D": ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
}
MOVES = ("U", "U'", "R", "R'", "F", "F'")
HOME = np.repeat(np.arange(6, dtype=np.uint8), 4)
HOME[3] = 6  # The starred white sticker on the upper-front-right corner.


def rotate(vec, axis, sign):
    return tuple(axis * np.dot(axis, vec) + sign * np.cross(axis, vec))


def _permutations():
    stickers = []
    for n, right, down in FACES.values():
        for row in (-1, 1):
            for col in (-1, 1):
                pos = np.array(n) + col * np.array(right) + row * np.array(down)
                stickers.append((tuple(pos), n))
    turns = []
    for move in MOVES:
        axis = np.array(FACES[move[0]][0])
        sign = 1 if move.endswith("'") else -1
        # The index array maps each destination sticker to its source.
        permutation = np.arange(len(stickers))
        for i, (pos, normal) in enumerate(stickers):
            if np.dot(axis, pos) == 1:
                dest = rotate(pos, axis, sign), rotate(normal, axis, sign)
                permutation[stickers.index(dest)] = i
        turns.append(permutation)
    return np.array(turns)


TURNS = _permutations()
