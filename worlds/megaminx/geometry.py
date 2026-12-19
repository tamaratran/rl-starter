"""The twelve faces of a Megaminx, their stickers, and what each turn does to them."""

from itertools import combinations

import numpy as np

PHI = (1 + 5**0.5) / 2
# Centre colours name the faces, from the top face down to the one underneath.
COLORS = (
    "white",
    "red",
    "green",
    "purple",
    "yellow",
    "blue",
    "sky",
    "orange",
    "lime",
    "pink",
    "brown",
    "grey",
)
HOWS = {"": 1, "'": 4, "2": 2, "2'": 3}  # fifths of a turn clockwise


def spin(axis, angle):
    """Rotation by an angle, clockwise seen from the tip of the axis."""
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(-angle) * cross + (1 - np.cos(angle)) * cross @ cross


def normals():
    """Outward unit normals: the top face, five around it, five below them, the one underneath."""
    found = []
    for a in (-1, 1):
        for b in (-PHI, PHI):
            found += [(0, a, b), (a, b, 0), (b, 0, a)]
    found = np.array(found) / np.hypot(1, PHI)
    top = found[0]
    side = np.cross(top, (0, 1, 0))
    lift = spin(side / np.linalg.norm(side), -np.arccos(top[1]))
    found = (
        found @ lift.T
    )  # stand it on a face: the first normal now points straight up
    ring = [n for n in found if abs(n[1]) < 0.9]
    # Clockwise seen from above, starting with the face toward the viewer; the lower
    # ring starts just to its right, so the sixth sits under the first two.
    order = sorted(
        ring, key=lambda n: (n[1] < 0, np.arctan2(-n[0], n[2]) % (2 * np.pi))
    )
    return np.array([(0, 1, 0), *order, (0, -1, 0)])


NORMALS = normals()
NEAR = NORMALS @ NORMALS.T > 0.4  # faces that share an edge, and each face with itself
CORNERS = [
    frozenset(t)
    for t in combinations(range(12), 3)
    if all(NEAR[a, b] for a, b in combinations(t, 2))
]
EDGES = [frozenset(t) for t in combinations(range(12), 2) if NEAR[t]]
REACH = 1 / (1 + 2 / 5**0.5)


def point(piece):
    """Where a corner or the middle of an edge is, on a solid whose faces are one unit out."""
    total = NORMALS[sorted(piece)].sum(axis=0)
    return total * (REACH if len(piece) == 3 else 1 / (1 + 1 / 5**0.5))


def around(face):
    """A face's five corners in order clockwise seen from outside, then the edges after each."""
    mine = [c for c in CORNERS if face in c]
    axis = NORMALS[face]
    start = point(mine[0]) - axis
    left = np.cross(start, axis)
    mine.sort(
        key=lambda c: (
            np.arctan2((point(c) - axis) @ left, (point(c) - axis) @ start)
            % (2 * np.pi)
        )
    )
    edges = [(a & b) for a, b in zip(mine, mine[1:] + mine[:1], strict=True)]
    return mine, edges


# Every sticker as (face, piece): per face its centre, five corners, then five edges.
STICKERS = [
    (face, piece)
    for face in range(12)
    for piece in (frozenset([face]), *around(face)[0], *around(face)[1])
]
MOVES = tuple(color + how for color in COLORS for how in HOWS)


def turns():
    """One index array per move: new_stickers = old_stickers[turns[move]]."""
    where = {sticker: i for i, sticker in enumerate(STICKERS)}
    table = []
    for name in MOVES:
        face, fifths = divmod(MOVES.index(name), 4)
        fifths = list(HOWS.values())[fifths]
        after = NORMALS @ spin(NORMALS[face], fifths * 2 * np.pi / 5).T
        carry = (after @ NORMALS.T).argmax(axis=1)  # which face each face lands on
        order = np.arange(len(STICKERS))
        for i, (side, piece) in enumerate(STICKERS):
            if face in piece:
                order[
                    where[int(carry[side]), frozenset(int(carry[f]) for f in piece)]
                ] = i
        table.append(order)
    return np.array(table)


TURNS = turns()
HOME = np.repeat(np.arange(12, dtype=np.uint8), 11)


def undo(sequence):
    """The moves that reverse a sequence."""
    return [m // 4 * 4 + (1, 0, 3, 2)[m % 4] for m in reversed(sequence)]
