import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.labyrinth import BALL, COLS, LONG, ROWS, SHORT
from worlds.labyrinth.film import pictures, reference
from worlds.labyrinth.line import (
    CLOCK,
    HOLE,
    LENGTHS,
    NEAR,
    LabyrinthLine,
    replay,
    solve,
)
from worlds.labyrinth.look import HEIGHT, WIDTH


def blind(length="short", seed=0):
    env = LabyrinthLine(length=length)
    env.render = lambda: None
    env.reset(seed=seed)
    return env


@pytest.mark.parametrize("length", LENGTHS)
def test_holes_sit_beside_the_line_and_never_on_it(length):
    for seed in range(8):
        env = blind(length, seed)
        assert len(env.holes) >= 4
        for hole in env.holes:
            gap = np.hypot(*(env.line - hole).T).min()
            assert HOLE + BALL * 0.5 < gap < 1.0
            assert 0 < hole[0] < COLS and 0 < hole[1] < ROWS
        assert np.allclose(env.ball, env.line[0])
        assert np.allclose(env.goal, env.line[-1])


@pytest.mark.parametrize("length", LENGTHS)
def test_reference_player_reaches_the_goal(length):
    for seed in range(4):
        env = blind(length, seed)
        actions = solve(env)
        _, info = replay(seed, actions, length)
        assert info["success"] and info["progress"] == 1.0
        assert info["reason"] == "reached the goal"


def test_same_seed_and_tilts_give_the_same_run():
    actions = solve(blind())[:12]
    first, one = replay(0, actions, "short")
    second, two = replay(0, actions, "short")
    assert one == two and 0 < one["progress"] < 1
    assert np.array_equal(first, second)
    assert not np.array_equal(blind(seed=0).line[-1], blind(seed=1).line[-1])


def test_reward_is_the_share_of_the_line_passed_and_paid_once():
    env = blind()
    actions = solve(env)
    seen, paid = [], []
    for action in actions:
        _, reward, done, _, info = env.step(action)
        seen.append(info["progress"])
        paid.append(reward)
    assert seen == sorted(seen)
    assert paid[:-1] == [0.0] * (len(paid) - 1) and paid[-1] == 1.0 and done


def test_falling_in_a_hole_keeps_the_progress_made():
    env = blind()
    actions = solve(env)
    for action in actions[: len(actions) // 2]:
        env.step(action)
    before = env.progress
    hole = env.holes[np.hypot(*(env.holes - env.ball).T).argmin()]
    done = False
    while not done:
        pull = (hole - env.ball) / np.hypot(*(hole - env.ball))
        _, reward, done, _, info = env.step((pull[0], pull[1], SHORT))
    assert info["reason"] == "fell in a hole" and not info["success"]
    assert 0 < before <= reward == info["progress"] < 1
    with pytest.raises(RuntimeError):
        env.step((0, 0, SHORT))


def test_cutting_across_the_board_earns_nothing_for_the_line_skipped():
    env = blind("long")
    env.ball = (
        env.goal + (0, 3 * NEAR) if env.goal[1] < ROWS / 2 else env.goal - (0, 3 * NEAR)
    )
    env.holes = np.empty((0, 2))
    env.bars = env.bars[:4]
    done = False
    while not done:
        pull = (env.goal - env.ball) / max(np.hypot(*(env.goal - env.ball)), 1e-9)
        _, reward, done, _, info = env.step((pull[0] * 0.3, pull[1] * 0.3, SHORT))
    assert info["reason"] == "left the line for the goal"
    assert reward < 0.2 and not info["success"]


def test_a_level_board_runs_out_the_clock():
    env = blind()
    done, count = False, 0
    while not done:
        _, reward, done, _, info = env.step((0, 0, LONG))
        count += 1
    assert (
        count == -(-CLOCK // LONG)
        and info["reason"] == "ran out of time"
        and reward == 0.0
    )


def test_the_marble_keeps_rolling_after_the_board_is_levelled():
    env = blind()
    env.holes, env.bars = np.empty((0, 2)), env.bars[:4]
    env.ball = np.array((1.0, ROWS / 2))
    env.step((1, 0, 0.3))
    fast = env.speed[0]
    env.step((0, 0, 1.0))
    assert env.speed[0] > 0.8 * fast > 0


def test_bad_commands_are_refused():
    env = blind()
    for action in ((2, 0, 1), (0, 0, 0.01), (0, 0, 3), (0, 0)):
        with pytest.raises(ValueError):
            env.step(action)


def test_picture_shows_where_the_marble_has_just_been():
    env = gym.make("Whim/LabyrinthLine-v0", length="short").unwrapped
    frame, _ = env.reset(seed=0)
    assert frame.shape == (HEIGHT, WIDTH, 3) and frame.dtype == np.uint8
    for action in solve(env)[:8]:
        moved, *_ = env.step(action)
    assert len(env.trail) >= 4
    env.trail = []
    assert not np.array_equal(moved, env.render())


def test_film_regrades_the_run_it_draws():
    row = reference(0)
    row["actions"] = row["actions"][:3]
    row["score"] = 0.5
    with pytest.raises(ValueError):
        list(pictures(row, "Reference"))
