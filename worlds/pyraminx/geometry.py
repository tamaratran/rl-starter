"""36 triangular facelets in integer barycentric coordinates of a tetrahedron."""

from math import cos, radians, sin, sqrt
from typing import Literal, get_args

import numpy as np

Move = Literal[
    "U",
    "U'",
    "L",
    "L'",
    "R",
    "R'",
    "B",
    "B'",
    "u",
    "u'",
    "l",
    "l'",
    "r",
    "r'",
    "b",
    "b'",
]
MOVES = get_args(Move)
AXES = "ULRB"
VERTICES = np.array(
    [
        (0, 1, 0),
        (-sqrt(2 / 3), -1 / 3, sqrt(2) / 3),
        (sqrt(2 / 3), -1 / 3, sqrt(2) / 3),
        (0, -1 / 3, -2 * sqrt(2) / 3),
    ]
)
FACES = ((0, 1, 2), (0, 2, 3), (0, 3, 1), (3, 2, 1))


def triangles(face):
    basis = np.eye(4, dtype=int)[list(face)]

    def point(i, j):
        return np.array([3 - i - j, i, j]) @ basis

    for i in range(3):
        for j in range(3 - i):
            yield (point(i, j), point(i + 1, j), point(i, j + 1))
            if i + j < 2:
                yield (point(i + 1, j), point(i + 1, j + 1), point(i, j + 1))


TILES = np.array([tile for face in FACES for tile in triangles(face)])
CENTERS = TILES.sum(axis=1)
TIPS = CENTERS.max(axis=1) == 7
HOME = np.repeat(np.arange(4, dtype=np.uint8), 9)


def rotate(points, axis, degrees):
    """Rodrigues rotation about a unit axis; negative angles appear clockwise."""
    angle = radians(degrees)
    return (
        points * cos(angle)
        + np.cross(axis, points) * sin(angle)
        + np.expand_dims(points @ axis, -1) * axis * (1 - cos(angle))
    )


def moving(move):
    axis = AXES.index(move[0].upper())
    return CENTERS[:, axis] >= (7 if move[0].islower() else 4)


def permutation(move):
    axis = VERTICES[AXES.index(move[0].upper())]
    rotated = rotate(VERTICES, axis, 120 if move.endswith("'") else -120)
    # Vertex labels after the rotation determine exact integer facelet destinations.
    destinations = (rotated @ VERTICES.T).argmax(axis=1)
    lookup = {tuple(center): i for i, center in enumerate(CENTERS)}
    perm = np.arange(36)
    for src in np.flatnonzero(moving(move)):
        center = CENTERS[src, np.argsort(destinations)]
        perm[lookup[tuple(center)]] = src
    return perm


TURNS = np.array([permutation(move) for move in MOVES])
