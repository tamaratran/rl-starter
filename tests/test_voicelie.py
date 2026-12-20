import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.voicelie import (
    PLACES,
    SENTENCES,
    VARIANTS,
    VOICES,
    VoiceLie,
    bank,
    replay,
    room,
    suspects,
)
from worlds.voicelie.solver import listen, pitch


def test_the_bank_holds_every_voice_saying_every_sentence():
    clips = bank()
    assert len(clips) == len(VOICES) == 12 and len(SENTENCES) == 24
    assert all(len(voice) == 24 for voice in clips)
    assert all(0.8 * 16000 < len(clip) < 5 * 16000 for voice in clips for clip in voice)
    low = np.median([pitch(clip) for clip in clips[0][:6]])
    high = np.median([pitch(clip) for clip in clips[11][:6]])
    assert low < 130 and high > 200
    assert len({room(each) for each in SENTENCES}) == len(PLACES) == 8


def test_a_seed_records_the_same_calls():
    first, second = VoiceLie(), VoiceLie()
    track, info = first.reset(seed=5)
    again, same = second.reset(seed=5)
    assert np.array_equal(track, again) and info["statements"] == same["statements"]
    assert track.dtype == np.float32 and np.abs(track).max() <= 1
    assert len(info["recordings"]) == len(info["spans"]) == 12
    for (start, end), each in zip(info["spans"], info["recordings"]):
        assert np.array_equal(track[start:end], each)
    other, _ = second.reset(seed=6)
    assert not np.array_equal(other, track)
    assert (
        first.observation_space.contains(track)
        and info["samples"] == info["spans"][-1][1]
    )
    assert not track[info["samples"] :].any()
    pages = first.pages()
    assert len(pages) == 12 and all(
        p.dtype == np.uint8 and p.shape[0] == 430 for p in pages
    )


@pytest.mark.parametrize("variant", VARIANTS)
def test_one_guest_lies_and_the_words_alone_do_not_say_who(variant):
    setting = VARIANTS[variant]
    env = VoiceLie(**setting)
    for seed in range(12):
        _, info = env.reset(seed=seed)
        said = info["statements"]
        guests = {}
        for (guest, _), each in zip(env.calls, said):
            guests.setdefault(guest, []).append(each)
        assert len(guests) == setting["callers"] and all(
            len(two) == 2 for two in guests.values()
        )
        moved = [g for g, two in guests.items() if room(two[0]) != room(two[1])]
        assert moved == [0]
        assert all(two[0] != two[1] for g, two in guests.items() if g)
        assert len(set(env.speaking)) == setting["callers"]
        open_pairs = suspects(said)
        assert env.liar in open_pairs and len(open_pairs) >= 2 * setting["callers"]
        assert "liar" not in info and "guests" not in info


def test_grading_and_bad_answers():
    env = VoiceLie(callers=4, voices="distinct", line="clean")
    with pytest.raises(RuntimeError):
        env.step([0, 1])
    env.reset(seed=3)
    for bad in (
        [0],
        [0, 8],
        [-1, 2],
        [0, 1, 2],
        3,
        None,
        ["0", "1"],
        [[0], [1]],
        [0.0, 1.0],
        [True, False],
    ):
        with pytest.raises(ValueError):
            env.step(bad)
    *_, reward, ended, cut, verdict = env.step(list(reversed(env.liar)))
    assert reward == 1.0 and ended and not cut and verdict["success"]
    with pytest.raises(RuntimeError):
        env.step(list(env.liar))
    honest = next(
        [n for n, (guest, _) in enumerate(env.calls) if guest == g] for g in (1,)
    )
    told = replay(3, honest, callers=4, voices="distinct", line="clean")
    assert (
        not told["success"]
        and told["reason"] == "named a guest who told the same story twice"
    )
    mixed = replay(
        3, [env.liar[0], honest[0]], callers=4, voices="distinct", line="clean"
    )
    assert mixed["reason"] == "named calls from two different guests"
    assert replay(3, np.array(env.liar), callers=4, voices="distinct", line="clean")[
        "success"
    ]
    twice = replay(3, [2, 2], callers=4, voices="distinct", line="clean")
    assert twice["reason"] == "named one recording twice" and not twice["success"]
    with pytest.raises(ValueError):
        VoiceLie(callers=7)
    with pytest.raises(ValueError):
        VoiceLie(voices="twins")


def test_the_liar_can_be_found_by_ear():
    env = gym.make("Whim/VoiceLie-v0", **VARIANTS["4-callers-distinct"]).unwrapped
    found = 0
    for seed in range(10):
        _, info = env.reset(seed=seed)
        found += (
            tuple(sorted(listen(info["recordings"], info["statements"]))) == env.liar
        )
    assert found >= 9
    env = gym.make("Whim/VoiceLie-v0", **VARIANTS["6-callers-mixed"]).unwrapped
    found = 0
    for seed in range(10):
        _, info = env.reset(seed=seed)
        found += (
            tuple(sorted(listen(info["recordings"], info["statements"]))) == env.liar
        )
    assert found >= 3  # the words alone leave 12 or more pairs open
