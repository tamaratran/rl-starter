"""Concert3D: a packed hall seen from eye level, graded by the simulator alone."""

import json

import numpy as np
import pytest

from worlds.concert3d import (
    BODY,
    COLORS,
    HATS,
    HEADCOUNT,
    LARGE,
    REACH,
    THROWN_OUT,
    Concert3D,
    replay,
)
from worlds.concert3d.film import film
from worlds.concert3d.scene import draw
from worlds.concert3d.solver import solve


def test_the_hall_is_packed_and_nobody_overlaps():
    env = Concert3D()
    env.reset(seed=1)
    spots = env.people["spot"]
    apart = np.hypot(*(spots[:, None] - spots[None]).transpose(2, 0, 1))
    assert len(spots) == HEADCOUNT >= 600
    assert apart[~np.eye(HEADCOUNT, dtype=bool)].min() > 2 * BODY


@pytest.mark.parametrize("seed", range(6))
def test_only_the_friend_wears_both_and_lookalikes_wear_one(seed):
    env = Concert3D()
    _, info = env.reset(seed=seed)
    people, names = env.people, list(COLORS)
    hat, top = (names.index(word) for word in info["friend"].split()[:5:4])
    beanie = (people["hat"] == HATS.index("beanie")) & (people["hat_color"] == hat)
    assert np.flatnonzero(beanie & (people["top"] == top)).tolist() == [env.friend]
    assert (people["top"] == top).sum() > 5


@pytest.mark.parametrize("seed", range(8))
def test_reference_walk_meets_the_friend_and_replays(seed):
    env = Concert3D()
    env.reset(seed=seed)
    actions = solve(env)
    assert env.info()["success"]
    assert np.hypot(*(env.people["spot"][env.friend] - env.spot)) < REACH
    assert replay(seed, actions)[1] == env.info()


def test_the_picture_changes_with_the_view_and_hides_the_answer():
    env = Concert3D()
    first, info = env.reset(seed=2)
    turned, *_ = env.step([90, 0])
    assert first.shape == (360, 640, 3) and np.any(first != turned)
    assert not {"spot", "position", "bearing", "x", "y"} & info.keys()


def test_walking_into_someone_stops_you_and_costs_time():
    env = Concert3D()
    env.reset(seed=3)
    nearest = env.people["spot"][
        np.hypot(*(env.people["spot"] - env.spot).T).argmin()
    ].copy()
    before = env.info()["remaining"]
    *_, info = env.step([env.bearing(nearest), 3])
    assert info["bumps"] == 1
    assert np.hypot(*(nearest - env.spot)) > 2 * BODY - 0.06
    assert before - info["remaining"] > 1.5


def test_walking_into_too_many_people_gets_you_thrown_out():
    env = Concert3D()
    env.reset(seed=3)
    for bumps in range(1, THROWN_OUT + 1):
        spots = env.people["spot"]
        nearest = spots[np.hypot(*(spots - env.spot).T).argmin()]
        *_, reward, done, _, info = env.step([env.bearing(nearest), 3])
        assert info["bumps"] == bumps and done == (bumps == THROWN_OUT)
    assert info["reason"] == "thrown out" and reward == 0 and not info["success"]
    with pytest.raises(RuntimeError):
        env.step([0, 1])


def test_standing_still_runs_out_of_time():
    env = Concert3D()
    env.reset(seed=4)
    for _ in range(400):
        *_, done, _, info = env.step([0, 0])
        if done:
            break
    assert info["reason"] == "out of time" and not info["success"]


def test_film_refuses_a_walk_that_regrades_differently(tmp_path):
    env = Concert3D()
    env.reset(seed=0)
    row = {"seed": 0, "actions": solve(env)[:2], "score": 1.0, "reason": "met friend"}
    with pytest.raises(ValueError, match="regraded"):
        film(row, "Test", tmp_path / "walk.mp4")
    assert not list(tmp_path.iterdir())
    row |= {"score": 0.0, "reason": "call limit"}
    assert (
        film(json.loads(json.dumps(row)), "Test", tmp_path / "walk.mp4").stat().st_size
    )


def test_the_hall_moves_with_the_clock_and_replays_the_same():
    env = Concert3D()
    env.reset(seed=4)
    still = env.state()
    later = still | {"clock": still["clock"] + 0.3}
    assert np.any(np.asarray(draw(still)) != np.asarray(draw(later)))
    assert np.array_equal(np.asarray(draw(later)), np.asarray(draw(later)))
    assert np.array_equal(later["people"]["spot"], still["people"]["spot"])


def test_film_shows_a_walk_whose_first_reply_was_refused(tmp_path):
    row = {"seed": 0, "actions": [], "score": 0.0, "reason": "sent no command"}
    assert film(row, "Test", tmp_path / "walk.mp4").stat().st_size


@pytest.mark.parametrize("seed", range(3))
def test_the_large_hall_holds_four_times_the_crowd_and_can_be_walked(seed):
    env = Concert3D(**LARGE)
    frame, _ = env.reset(seed=seed)
    spots = env.people["spot"]
    assert len(spots) == 4 * HEADCOUNT and frame.shape == (360, 640, 3)
    assert spots[:, 0].max() > 40 and spots[:, 1].max() > 30
    actions = solve(env)
    assert env.info()["success"] and len(actions) <= 80
    assert replay(seed, actions, **LARGE)[1] == env.info()
