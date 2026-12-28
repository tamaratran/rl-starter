"""Rules every registered environment follows, whatever it simulates."""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from test_cottagebowl_real import flat_stills
from test_keysound import write_take

import worlds  # noqa: F401
from worlds.cottagebowl import real
from worlds.keysound import LETTERS

IDS = sorted(name for name in gym.registry if name.startswith("Whim/"))
LIMIT = 400


@pytest.fixture(params=IDS)
def make(request, tmp_path, monkeypatch):
    kwargs = {}
    if request.param == "Whim/CottageBowlReal-v0":
        monkeypatch.setattr(real, "stills", flat_stills)  # no video is fetched
    if request.param == "Whim/Keysound-v0":
        write_take(tmp_path, {"calibration": LETTERS + " ", "sentences": "the fox"})
        kwargs["take"] = tmp_path
    return lambda: gym.make(request.param, disable_env_checker=True, **kwargs)


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return np.array_equal(np.asarray(a), np.asarray(b))


def play(env, seed):
    """Random actions until the episode ends."""
    env.action_space.seed(seed)
    steps = [env.reset(seed=seed)[0]]
    for _ in range(LIMIT):
        obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        steps.append((obs, reward, terminated, truncated))
        if terminated or truncated:
            return steps
    pytest.fail(f"Episode still running after {LIMIT} steps")


def test_every_environment_is_covered():
    assert len(IDS) == 52


def test_gymnasium_api(make):
    check_env(make().unwrapped, skip_render_check=True)


def test_same_seed_replays_the_same_episode(make):
    first, second = play(make(), 3), play(make(), 3)
    assert len(first) == len(second)
    assert same(first[0], second[0])
    for (a, *x), (b, *y) in zip(first[1:], second[1:]):
        assert same(a, b) and x == y


def test_random_play_ends_and_stays_inside_the_spaces(make):
    env = make()
    for seed in range(3):
        steps = play(env, seed)
        assert env.observation_space.contains(steps[0])
        for obs, reward, _, _ in steps[1:]:
            assert env.observation_space.contains(obs)
            assert np.isfinite(reward)


def test_finished_episode_refuses_more_actions(make):
    env = make()
    play(env, 0)
    with pytest.raises(RuntimeError):
        env.unwrapped.step(env.action_space.sample())


def test_acting_before_reset_is_refused(make):
    env = make().unwrapped
    with pytest.raises(RuntimeError):
        env.step(env.action_space.sample())
