import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.vinyl import ALL, WHITE, Vinyl, replay, spell
from worlds.vinyl.photo import hertz, swing
from worlds.vinyl.reader import read


def test_the_same_seed_presses_the_same_record():
    env = gym.make("Whim/Vinyl-v0", count=4).unwrapped
    first, info = env.reset(seed=3)
    again, _ = env.reset(seed=3)
    other, _ = env.reset(seed=4)
    assert first.shape == (580, 1800, 3) and env.observation_space.contains(first)
    assert (first == again).all() and (first != other).any()
    assert info["notes"] == WHITE and 55 <= info["radius_mm"] <= 84
    assert "tune" not in info and not info["success"]


@pytest.mark.parametrize(("count", "sharps"), [(4, False), (12, True)])
def test_the_photograph_alone_holds_the_tune(count, sharps):
    env = Vinyl(count=count, sharps=sharps)
    for seed in range(3):
        picture, info = env.reset(seed=seed)
        names = read(picture, info["radius_mm"], info["notes"], count)
        assert replay(seed, count, sharps, names)[0] == 1.0


def test_one_wrong_note_loses():
    env = Vinyl(count=5)
    env.reset(seed=0)
    tune = env.reference()
    assert (np.diff(tune) != 0).all()
    wrong = tune.copy()
    wrong[2] = (wrong[2] + 1) % len(WHITE)
    *_, info = env.step(wrong)
    assert info["reason"] == "1 wrong" and not info["success"]
    assert info["tune"] == [WHITE[n] for n in tune]
    with pytest.raises(RuntimeError):
        env.step(tune)
    env.reset(seed=0)
    for bad in (tune[:4], [*tune[:4], len(WHITE)]):
        with pytest.raises(ValueError, match="every note"):
            env.step(bad)
    with pytest.raises(ValueError, match="1 to 12"):
        Vinyl(count=13)


def test_notes_are_pitched_and_spelled_as_on_a_piano():
    assert hertz("A4") == 440 and hertz("C4") == pytest.approx(261.63, abs=0.01)
    assert hertz("C#4") == pytest.approx(277.18, abs=0.01)
    assert swing("C5") < swing("C4") < swing("C3") <= 0.045
    assert len(ALL) == 25 and len(WHITE) == 15
    assert [spell(n) for n in ("c#4", " Db4 ", "B♭3", "C♯3", "C5")] == [
        "C#4",
        "C#4",
        "A#3",
        "C#3",
        "C5",
    ]
    assert [spell(n) for n in ("H4", "C6", "", 4, None)] == [None] * 5


def test_model_names_are_graded_by_the_simulator(monkeypatch, tmp_path):
    env = Vinyl(count=4)
    env.reset(seed=1)
    key = [WHITE[n] for n in env.tune]
    miss = [*key[:3], next(n for n in WHITE if n != key[3])]
    replies = iter([key, [n.lower() for n in key], miss, key[:3], [*key[:3], "C#4"], 7])
    seen = []

    def ask(model, prompt, image, schema, cache):
        seen.append((prompt, image.size))
        return {"proposal": {"notes": next(replies)}}

    monkeypatch.setattr(extra, "ask", ask)
    size = extra.VINYLS["4 notes, white keys"]
    results = [extra.vinyl("m", tmp_path, size, 1)[:2] for _ in range(6)]
    assert results == [
        (1.0, "every note right"),
        (1.0, "every note right"),
        (0.0, "1 wrong"),
        (0.0, "did not name 4 notes"),
        (0.0, "did not name 4 notes"),
        (0.0, "did not name 4 notes"),
    ]
    prompt, shape = seen[0]
    assert shape == (1800, 580) and f"{env.radius} mm from the spindle" in prompt
    assert "45 rpm" in prompt and not any(f" {n}," in prompt for n in ("C#4",))
    kinds = [kind for name, kind, *_ in extra.jobs(None) if name == "vinyl"]
    assert len(kinds) == 18 and set(kinds) == set(extra.VINYLS)


def test_replay_scores_a_saved_answer_that_is_not_notes_as_a_loss():
    for names in (["C4"], ["C4", "E4", "G4", "I cannot tell"], None):
        reward, info = replay(0, 4, False, names)
        assert reward == 0.0 and info["reason"] == "did not name 4 notes"
