import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.bags import TELLS, Bags, replay
from worlds.bags.studio import CATALOGUE, GENUINE, SIDE, photograph
from worlds.bench import extra


def test_every_tell_changes_the_bag_and_only_part_of_it():
    assert set(TELLS) == set(GENUINE)
    real = np.asarray(photograph(GENUINE, "chestnut", CATALOGUE), int)
    for name, kinds in TELLS.items():
        for value in {*kinds[0], *kinds[1]}:
            assert value != GENUINE[name]
            fake = np.asarray(
                photograph({**GENUINE, name: value}, "chestnut", CATALOGUE), int
            )
            moved = np.abs(fake - real).max(axis=2) > 40
            assert moved.sum() >= 25, (name, value)
            assert moved[:120].sum() == 0  # the handle and backdrop never give it away


def test_rows_mix_fakes_with_genuine_bags_and_say_why():
    env = gym.make("Whim/Bags-v0", count=6, tells=2, quiet=True).unwrapped
    for seed in range(3):
        photos, info = env.reset(seed=seed)
        assert photos.shape == (7, SIDE, SIDE, 3) and info["bags"] == 6
        assert 0 < env.fake.sum() < 6
        for fake, spec, why in zip(env.fake, env.specs, env.why, strict=True):
            changed = sorted(name for name in GENUINE if spec[name] != GENUINE[name])
            assert changed == sorted(why) and len(why) == (2 if fake else 0)
            assert all(spec[name] in TELLS[name][1] for name in why)
        # No two photographs alike, fake or not.
        assert len({photo.tobytes() for photo in photos}) == 7


def test_only_calling_every_bag_right_wins():
    env = Bags(count=4)
    env.reset(seed=2)
    key = env.reference()
    fakes = [n + 1 for n in np.flatnonzero(key)]
    *_, info = env.step(key)
    assert (
        info["success"] and info["fakes"] == fakes and set(info["tells"]) == set(fakes)
    )
    with pytest.raises(RuntimeError):
        env.step(key)
    assert replay(2, 4, 1, False, fakes)[0] == 1
    reward, info = replay(2, 4, 1, False, [])
    assert reward == 0 and info["reason"] == f"{len(fakes)} wrong"
    assert replay(2, 4, 1, False, [1, 2, 3, 4])[1]["wrong"] == 4 - len(fakes)
    env.reset(seed=2)
    with pytest.raises(ValueError, match="every bag"):
        env.step([1, 0])


def test_bad_settings_are_refused():
    with pytest.raises(ValueError, match="2 to 16"):
        Bags(count=1)
    with pytest.raises(ValueError, match="1 to 3"):
        Bags(tells=4)


def test_model_calls_are_graded_by_the_simulator(monkeypatch, tmp_path):
    env = Bags(**extra.BAG_ROWS["4-obvious"])
    env.reset(seed=1)
    key = [int(n) + 1 for n in np.flatnonzero(env.fake)]
    other = next(n for n in range(1, 5) if n not in key)
    replies = iter([key, [*key, other], [9], [key[0], key[0]], [[1]], []])
    seen = []

    def ask(model, prompt, images, schema, cache):
        seen.append((prompt, len(images)))
        return {"proposal": {"fakes": next(replies)}}

    monkeypatch.setattr(extra, "ask", ask)
    results = [extra.bags("m", tmp_path, "4-obvious", 1)[:2] for _ in range(6)]
    assert results == [
        (1.0, "every bag right"),
        (0.0, "1 wrong"),
        (0.0, "named no bags"),
        (0.0, "named no bags"),
        (0.0, "named no bags"),
        (0.0, f"{len(key)} wrong"),
    ]
    assert seen[0][1] == 5 and "Bag 1 to Bag 4" in seen[0][0]
    names = [(job[0], job[1]) for job in extra.jobs(None)]
    assert names.count(("bags", "12-subtle")) == 6
