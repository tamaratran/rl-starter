"""Sticker permutations for every face turn of a cube with any number of layers."""

import re
from functools import cache

import numpy as np

# Each face seen from outside: outward normal, picture-right, picture-down.
FACES = {
    "U": ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
    "L": ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "F": ((0, 0, 1), (1, 0, 0), (0, -1, 0)),
    "R": ((1, 0, 0), (0, 0, -1), (0, -1, 0)),
    "B": ((0, 0, -1), (-1, 0, 0), (0, -1, 0)),
    "D": ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
}
COLORS = ("white", "orange", "green", "red", "blue", "yellow")


def rotate(vec, axis, quarter):
    """Turn a vector by quarter-turns, clockwise seen from the tip of the axis."""
    vec, axis = np.array(vec), np.array(axis)
    for _ in range(quarter % 4):
        vec = axis * (axis @ vec) - np.cross(axis, vec)
    return tuple(int(v) for v in vec)


@cache
def stickers(size):
    """(position, normal) of every sticker, face by face, row by row."""
    span = [2 * i - (size - 1) for i in range(size)]  # cubie centres, two apart
    found = []
    for normal, right, down in FACES.values():
        for row in span:
            for col in span:
                at = (
                    (size - 1) * np.array(normal)
                    + col * np.array(right)
                    + row * np.array(down)
                )
                found.append((tuple(int(v) for v in at), normal))
    return found


def split(name):
    """A turn's layers as (first, last) counted in from its face, its face, and its quarters."""
    depth, face, how = re.fullmatch(r"(\d*)([UDLRFB])(w?['2]?)", name).groups()
    quarter = 3 if how.endswith("'") else 2 if how.endswith("2") else 1
    first = int(depth or 1)
    return (1 if "w" in how else first, 2 if "w" in how else first), face, quarter


@cache
def moves(size):
    """Names of the turns: U, U' and U2 for each face, then wide turns on four layers.

    From five layers up there are no wide turns; a number picks one layer instead,
    counted in from the face: 3R is the third layer from the right. The middle layer
    of an odd cube is named from U, R and F only.
    """
    hows = ("", "'", "2")
    names = [face + how for face in "UDLRFB" for how in hows]
    if size == 4:
        names += [face + "w" + how for face in "UDLRFB" for how in hows]
    for layer in range(2, size // 2 + 1) if size > 4 else ():
        names += [f"{layer}{face}{how}" for face in "UDLRFB" for how in hows]
    if size > 4 and size % 2:
        names += [f"{size // 2 + 1}{face}{how}" for face in "URF" for how in hows]
    return tuple(names)


@cache
def turns(size):
    """One index array per move: new_stickers = old_stickers[turns[move]]."""
    all_stickers = stickers(size)
    where = {sticker: i for i, sticker in enumerate(all_stickers)}
    places = np.array([at for at, _ in all_stickers])
    table = []
    for name in moves(size):
        (first, last), face, quarter = split(name)
        axis = np.array(FACES[face][0])
        layer = (size - 1 - places @ axis) // 2 + 1  # 1 is the face itself
        order = np.arange(len(all_stickers))
        for i in np.flatnonzero((layer >= first) & (layer <= last)):
            at, normal = all_stickers[i]
            order[where[rotate(at, axis, quarter), rotate(normal, axis, quarter)]] = i
        table.append(order)
    return np.array(table)


def home(size):
    return np.repeat(np.arange(6, dtype=np.uint8), size * size)


def undo(size, sequence):
    """The moves that reverse a sequence."""
    names = moves(size)
    back = []
    for move in reversed(sequence):
        name = names[move]
        flip = (
            name[:-1]
            if name.endswith("'")
            else name
            if name.endswith("2")
            else name + "'"
        )
        back.append(names.index(flip))
    return back
