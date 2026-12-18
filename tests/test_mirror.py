import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.mirror import HOME, NAMES, Mirror, replay


def test_solved_block_has_26_different_pieces_and_no_gaps():
    sizes = {
        tuple(np.round(b[1] - b[0], 2)) + tuple(np.sign(b.mean(axis=0))) for b in HOME
    }
    assert len(sizes) == 26
    assert np.isclose(
        sum(np.prod(b[1] - b[0]) for b in HOME) + 8,
        np.prod(HOME[:, 1].max(0) - HOME[:, 0].min(0)),
    )


def test_a_turn_makes_it_lumpy_and_four_bring_it_back():
    env = gym.make("Whim/Mirror-v0").unwrapped
    flat, info = env.reset(seed=1, options={"depth": 1})
    assert flat.shape == (520, 960, 3) and not info["success"]
    env.spin[:] = np.eye(3, dtype=int)
    assert env.solved()
    smooth = env.render()
    for count in range(4):
        frame, reward, solved, _, info = env.step(NAMES.index("R"))
        assert solved == (count == 3) and reward == float(solved)
        assert (frame != smooth).any() != solved
    with pytest.raises(RuntimeError):
        env.step(0)


def test_right_turn_carries_the_top_front_piece_to_the_back():
    env = Mirror()
    env.reset(seed=0)
    env.spin[:] = np.eye(3, dtype=int)
    env.turn(NAMES.index("R"))
    boxes = env.boxes()
    moved = boxes[
        (boxes[:, 0, 0] >= 1) & (boxes[:, 0, 1] >= 1) & (boxes[:, 1, 2] <= -1)
    ][0]
    # Its tall front-to-back side was the reach of the front face, now it points back.
    assert np.allclose(moved[1] - moved[0], [3.05, 2.21, 2.63])
    assert np.isclose(moved[0, 2], -1 - 2.63)


def test_scramble_reversed_solves_and_replay_stops_at_the_end():
    env = Mirror()
    for depth in (2, 25):
        _, info = env.reset(seed=4, options={"depth": depth})
        assert not info["success"] and len(env.scramble) == depth
        assert replay(4, depth, np.array(env.reference()))[1]["success"]
        assert replay(4, depth, [*env.reference(), 0, 0])[1]["success"]
        assert not replay(4, depth, env.reference()[:-1])[1]["success"]
    with pytest.raises(ValueError, match="1 to 100"):
        env.reset(options={"depth": 0})


def test_spinning_a_centre_in_place_still_counts_as_solved():
    env = Mirror()
    env.reset(seed=0)
    env.spin[:] = np.eye(3, dtype=int)
    # R L' turns everything but the middle slice; with the block rolled back the
    # centres of the other four faces have each moved round, the block looks the same.
    for name in ("R", "L'") * 4:
        env.turn(NAMES.index(name))
    assert env.solved()
