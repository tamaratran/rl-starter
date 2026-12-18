import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.megaminx import Megaminx, replay
from worlds.megaminx.geometry import CORNERS, EDGES, HOME, MOVES, NORMALS, TURNS, undo
from worlds.megaminx.scene import tiles


def test_twelve_faces_of_eleven_stickers():
    assert len(CORNERS) == 20 and len(EDGES) == 30 and len(HOME) == 132
    assert np.allclose(NORMALS[0], (0, 1, 0)) and np.allclose(NORMALS[11], (0, -1, 0))
    assert np.allclose(NORMALS[1][[0]], 0) and NORMALS[1][2] > 0  # Red faces the viewer
    assert (NORMALS[1:6, 1] > 0).all() and (NORMALS[6:11, 1] < 0).all()
    assert len(MOVES) == 48 == len(TURNS)


def test_every_turn_moves_one_face_and_the_rim_of_its_five_neighbours():
    for name, order in zip(MOVES, TURNS, strict=True):
        assert sorted(order) == list(range(132))
        moved = np.flatnonzero(order != np.arange(132))
        assert len(moved) == 25, name
        face = MOVES.index(name) // 4
        assert (moved // 11 == face).sum() == 10
        assert all(
            (moved // 11 == other).sum() == 3 for other in set(moved // 11) - {face}
        )
    for move in range(48):
        assert (HOME[TURNS[move]][TURNS[undo([move])[0]]] == HOME).all()
    five = HOME
    for _ in range(5):
        five = five[TURNS[MOVES.index("sky")]]
    assert (five == HOME).all()
    assert (
        HOME[TURNS[MOVES.index("green")]][TURNS[MOVES.index("green")]]
        == HOME[TURNS[MOVES.index("green2")]]
    ).all()


def test_white_turns_clockwise_seen_from_above():
    after = HOME[TURNS[MOVES.index("white")]].reshape(12, 11)
    # Red faces the viewer and green is to its left: clockwise from above carries red's rim to green.
    assert sorted(after[2]).count(1) == 3 and sorted(after[1]).count(5) == 3
    assert (after[0] == 0).all() and (after[6:] == HOME.reshape(12, 11)[6:]).all()


def test_stickers_tile_each_face_without_overlap():
    def area(tile):
        return (
            sum(
                np.linalg.norm(np.cross(tile[i] - tile[0], tile[i + 1] - tile[0]))
                for i in range(1, len(tile) - 1)
            )
            / 2
        )

    outlines = tiles()
    whole = 5 * area(np.array([NORMALS[0], outlines[1][0], outlines[2][0]]))
    for face in range(12):
        assert np.isclose(
            sum(area(t) for t in outlines[face * 11 : face * 11 + 11]), whole
        )
        assert all(
            np.allclose(t @ NORMALS[face], 1)
            for t in outlines[face * 11 : face * 11 + 11]
        )


def test_scramble_reversed_solves():
    env = gym.make("Whim/Megaminx-v0").unwrapped
    for depth in (40,):
        frame, info = env.reset(seed=2, options={"depth": depth})
        assert frame.shape == (968, 1200, 3) == env.observation_space.shape
        assert not info["success"] and len(env.scramble) == depth
        assert replay(2, depth, np.array(env.reference()))[1]["success"]
        assert not replay(2, depth, env.reference()[1:])[1]["success"]
    solved = replay(2, 40, env.reference())[0]
    assert (solved != frame).any()
    with pytest.raises(ValueError, match="1 to 200"):
        env.reset(options={"depth": 201})
    with pytest.raises(RuntimeError):
        Megaminx().step(0)
