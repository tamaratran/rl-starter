import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.shuffle import FELT, SHOWN, film, schedule
from worlds.shuffle.solver import follow


def make(**kwargs):
    return gym.make("Whim/Shuffle-v0", **kwargs).unwrapped


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"pace": 2, "swaps": 40},
        {"pace": 5, "cards": 7},
        {"pace": 6, "cards": 7},
        {"cards": 2, "swaps": 5},
    ],
)
def test_reference_watcher_finds_the_card_from_the_frames(kwargs):
    env = make(**kwargs)
    for seed in range(8):
        video, _ = env.reset(seed=seed)
        *_, verdict = env.step(follow(video))
        assert verdict["success"]


def test_card_is_shown_then_hidden_and_the_last_frame_gives_nothing_away():
    env = make()
    video, info = env.reset(seed=4)
    assert info["frames"] == len(video) == SHOWN + 1 + 24 * 3
    assert not np.array_equal(video[0], video[SHOWN])
    assert np.array_equal(video[SHOWN], video[-1])
    assert (video[-1][0, 0] == FELT).all()


def test_wrong_place_loses_and_the_card_is_turned_over():
    env = make()
    env.reset(seed=2)
    before = env.render()
    _, reward, ended, _, verdict = env.step((env.place + 1) % env.cards)
    assert (reward, ended, verdict["success"]) == (0.0, True, False)
    assert verdict["place"] == env.place
    assert not np.array_equal(before, env.render())


def test_seeds_differ_and_places_are_spread():
    env = make()
    ends = set()
    for seed in range(50):
        env.reset(seed=seed)
        ends.add(env.place)
    assert ends == set(range(7))


def test_swaps_at_the_same_time_can_cross_and_use_distinct_cards():
    crossed = False
    for pairs in schedule(np.random.default_rng(0), 7, 200):
        assert len(pairs) in (1, 2)
        assert all(a < b for a, b in pairs)
        if len(pairs) == 2:
            (a, b), (c, d) = pairs
            assert len({a, b, c, d}) == 4
            if a < c < b:
                crossed = True
    assert crossed


def test_film_reports_where_each_card_ends():
    video, order = film(range(3), [[(0, 2)], [(0, 1)]], 2, 0)
    assert order == [1, 2, 0]
    assert follow(video) == 2


def test_bad_settings_and_actions_are_refused():
    for kwargs in ({"cards": 8}, {"cards": 1}, {"pace": 1}, {"pace": 7}, {"swaps": 0}):
        with pytest.raises(ValueError):
            make(**kwargs)
    env = make()
    env.reset(seed=0)
    for action in (7, -1, 1.0, True):
        with pytest.raises(ValueError):
            env.step(action)
