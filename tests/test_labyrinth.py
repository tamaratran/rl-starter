"""Labyrinth: tilt a marble past the holes to the goal, graded by the simulator."""

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.labyrinth import (
    BALL,
    CLOCK,
    HOLE,
    HOLES,
    LONG,
    SHORT,
    Labyrinth,
    replay,
    route,
    solve,
    walls,
)
from worlds.labyrinth.film import film, pictures
from worlds.labyrinth.scene import COLS, HEIGHT, ROWS, WIDTH


def board(seed=0):
    env = Labyrinth()
    env.reset(seed=seed)
    return env


def empty(holes=(), goal=(COLS - 1, ROWS - 1), start=(0, 0)):
    """A board with no inner walls, to test the rolling alone."""
    env = board()
    cells = [(x, y) for x in range(COLS) for y in range(ROWS)]
    env.doors = {
        frozenset((a, b))
        for a in cells
        for b in cells
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
    }
    env.bars = walls(env.doors)
    env.holes, env.goal, env.start = list(holes), goal, start
    env.ball = np.array(start, dtype=float) + 0.5
    return env


@pytest.mark.parametrize("seed", range(8))
def test_every_board_has_a_safe_route_and_the_reference_player_wins(seed):
    env = board(seed)
    assert len(env.holes) == HOLES == len(set(env.holes))
    assert env.start not in env.holes and env.goal not in env.holes
    path = route(env.doors, env.start, env.goal, set(env.holes))
    assert path[0] == env.start and path[-1] == env.goal and len(path) >= 8
    actions = solve(env)
    _, info = replay(seed, actions)
    assert info["success"] and info["reason"] == "reached the goal"
    assert np.allclose(env.ball, np.array(env.start) + 0.5)


def test_same_seed_same_board_and_other_seeds_differ():
    a, b, c = board(3), board(3), board(4)
    assert a.doors == b.doors and a.holes == b.holes and a.goal == b.goal
    assert (a.doors, a.holes) != (c.doors, c.holes)
    assert np.array_equal(a.render(), b.render())


def test_the_marble_rolls_downhill_and_slows_when_level():
    env = empty()
    env.step((1, 0, 0.5))
    assert env.speed[0] > 0.5 and abs(env.speed[1]) < 1e-9 and env.ball[0] > 0.6
    env.step((0, 1, 0.5))
    assert env.speed[1] > 0.5
    fast = np.hypot(*env.speed)
    env.step((0, 0, 1.0))
    assert np.hypot(*env.speed) < fast / 5


def test_walls_stop_the_marble():
    env = empty()
    env.step((-1, -1, 2.0))
    assert np.allclose(env.ball, BALL + 0.05, atol=0.01)
    env = board(0)
    for _ in range(12):
        env.step((1, 1, 2.0)) if env.reason == "rolling" else None
    assert 0 < env.ball[0] < COLS and 0 < env.ball[1] < ROWS


def test_a_hole_ends_the_run_and_the_goal_wins_it():
    env = empty(holes=[(3, 0)])
    done = False
    while not done:
        _, reward, done, _, info = env.step((1, 0, 0.2))
    assert (reward, info["reason"], info["success"]) == (0.0, "fell in a hole", False)
    assert np.allclose(env.ball, (3.5, 0.5))
    with pytest.raises(RuntimeError):
        env.step((0, 0, 0.1))
    env = empty(goal=(3, 0))
    done = False
    while not done:
        _, reward, done, _, info = env.step((1, 0, 0.2))
    assert (reward, info["reason"], info["success"]) == (1.0, "reached the goal", True)


def test_passing_beside_a_hole_is_safe():
    env = empty(holes=[(3, 0)])
    env.ball = np.array((0.5, 0.5 + HOLE + 0.05))
    for _ in range(12):
        env.step((1, 0, 0.2))
    assert env.reason == "rolling" and env.ball[0] > 4


def test_the_clock_runs_out():
    env = empty(goal=(COLS - 1, ROWS - 1))
    done, count = False, 0
    while not done:
        _, reward, done, _, info = env.step((-1, -1, LONG))
        count += 1
    assert count == CLOCK / LONG and reward == 0.0
    assert info["reason"] == "ran out of time" and info["seconds_left"] == 0


def test_gym_make_and_bad_actions():
    env = gym.make("Whim/Labyrinth-v0")
    frame, info = env.reset(seed=0)
    assert frame.shape == (HEIGHT, WIDTH, 3) and frame.dtype == np.uint8
    assert info["seconds_left"] == CLOCK
    for bad in ((2, 0, 1), (0, 0, 0.01), (0, 0, 3), (0, 0), (float("nan"), 0, 1)):
        with pytest.raises(ValueError):
            env.unwrapped.step(bad)


def test_the_picture_shows_the_tilt():
    env = board(0)
    level = env.render()
    env.step((1, 0, SHORT))
    assert (env.render() != level).mean() > 0.2


def test_model_sees_only_the_picture_and_its_own_commands(monkeypatch):
    env = board(1)
    script = iter(solve(env, hold=1.0))
    prompts = []

    def ask(model, prompt, image, schema, cache, **_):
        prompts.append(prompt)
        assert image.size == (WIDTH, HEIGHT)
        right, toward, seconds = next(script)
        return {
            "proposal": {
                "tilt_right": right,
                "tilt_toward": toward,
                "seconds": seconds,
            },
            "request_hash": "h",
            "input_tokens": 1,
            "output_tokens": 1,
            "cost": 0.0,
            "seconds": 0.0,
        }

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, more = extra.labyrinth("m", None, 1)
    assert reason in ("reached the goal", "fell in a hole", "ran out of commands")
    assert replay(1, more["actions"])[1]["success"] == bool(score)
    assert len(prompts) <= extra.TILTS
    assert not any(str(env.goal) in p or 'holes":' in p for p in prompts)

    script = iter([(0, 0, 99), ("left", 0, 1)])
    score, reason, _, more = extra.labyrinth("m", None, 1)
    assert (score, reason) == (0.0, "sent no command")
    assert more["actions"] == [[0.0, 0.0, LONG]]

    script = iter([(0, 0, 0.1)] * 100)
    score, reason, _, more = extra.labyrinth("m", None, 1)
    assert (score, reason) == (0.0, "ran out of commands")
    assert len(more["actions"]) == extra.TILTS


def test_film_plays_the_same_run_and_refuses_a_wrong_score(tmp_path):
    env = board(0)
    actions = [list(a) for a in solve(env, hold=0.35)]
    _, info = replay(0, actions)
    row = {
        "seed": 0,
        "actions": actions,
        "score": float(info["success"]),
        "reason": info["reason"],
    }
    assert sum(1 for _ in pictures(row, "m")) > 30
    assert film(row, "m", tmp_path / "a.mp4").stat().st_size > 1000
    with pytest.raises(ValueError):
        film(row | {"score": 1.0 - row["score"]}, "m", tmp_path / "b.mp4")
    assert not (tmp_path / "b.mp4").exists()
    none = {"seed": 0, "actions": [], "score": 0.0, "reason": "sent no command"}
    assert film(none, "m", tmp_path / "c.mp4").exists()


def test_a_route_that_fills_the_board_is_carved_again():
    env = board(304)
    assert len(env.holes) == HOLES
    assert route(env.doors, env.start, env.goal, set(env.holes))


@pytest.mark.parametrize("seed", range(3))
def test_the_large_board_is_four_times_the_maze_and_can_be_won(seed):
    from worlds.labyrinth import LARGE

    env = Labyrinth(**LARGE)
    frame, info = env.reset(seed=seed)
    assert frame.shape == (HEIGHT, WIDTH, 3) and info["seconds_left"] == 180
    assert len(env.holes) == 30 == len(set(env.holes))
    assert max(x for x, _ in env.holes) >= COLS and max(y for _, y in env.holes) >= ROWS
    safe = route(env.doors, env.start, env.goal, set(env.holes))
    assert len(safe) > COLS + ROWS and env.state()["size"] == (16, 12)
    # Every shut edge of the whole board is a wall: a spanning maze plus the extra doors.
    edges = 16 * 11 + 12 * 15
    assert len(env.doors) == 16 * 12 - 1 + LARGE["gaps"]
    assert len(env.bars) == 4 + edges - len(env.doors)
    assert max(bar[2] for bar in env.bars[4:]) > 15  # walls reach the far columns
    actions = solve(env)
    assert sum(a[2] for a in actions) < 180
    _, done = replay(seed, actions, **LARGE)
    assert done["success"]


def test_the_large_board_fits_the_same_picture():
    from worlds.labyrinth import LARGE
    from worlds.labyrinth.scene import lens

    small, large = lens((0, 0)), lens((0, 0), (LARGE["cols"], LARGE["rows"]))
    for (x, y), (bx, by) in zip(
        ((0, 0), (COLS, ROWS), (COLS, 0)), ((0, 0), (16, 12), (16, 0)), strict=True
    ):
        assert np.allclose(small(x, y), large(bx, by))


def test_the_large_benchmark_board_saves_its_size(monkeypatch):
    from worlds.bench import extra
    from worlds.labyrinth import LARGE

    def ask(model, prompt, image, schema, cache):
        assert "of at most 2," in prompt
        return {
            "proposal": {"tilt_right": 0, "tilt_toward": 0, "seconds": 0.1},
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0.0,
            "seconds": 0.0,
            "request_hash": "x",
        }

    monkeypatch.setattr(extra, "ask", ask)
    monkeypatch.setattr(extra, "TILTS_LARGE", 2)
    score, reason, _, saved = extra.labyrinth("m", None, 0, large=True)
    assert (score, reason) == (0.0, "ran out of commands")
    assert saved["size"] == LARGE and len(saved["actions"]) == 2
