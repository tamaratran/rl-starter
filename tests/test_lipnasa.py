from collections import Counter

import gymnasium as gym
import numpy as np
import pytest
from PIL import Image

import worlds  # noqa: F401
from worlds.lipnasa import FPS, HERE, VARIANTS, LipReadNASA, candidates, library, replay


def test_a_seed_shows_the_same_clip_and_list():
    first, second = LipReadNASA(), LipReadNASA()
    video, info = first.reset(seed=3)
    again, same = second.reset(seed=3)
    assert np.array_equal(video, again)
    assert info["sentences"] == same["sentences"] and first.said == second.said
    assert video.dtype == np.uint8 and video.shape[1:] == (400, 400, 3)
    assert info["frames"] == len(video) and info["fps"] == FPS == 15
    assert first.observation_space.contains(video)
    assert {tuple(LipReadNASA().reset(seed=s)[1]["sentences"]) for s in range(6)} != {
        tuple(info["sentences"])
    }


def test_the_model_is_told_nothing_about_the_answer():
    env = LipReadNASA()
    _, info = env.reset(seed=1)
    assert set(info) == {"statement", "sentences", "frames", "fps"}
    assert env.verdict is None


def test_every_clip_is_a_silent_film_of_its_stated_length():
    clips = library()
    assert len(clips) >= 16 and len({each["said"] for each in clips}) == len(clips)
    assert {p.name for p in HERE.glob("*.webp")} == {each["file"] for each in clips}
    for each in clips:
        with Image.open(HERE / each["file"]) as moving:
            assert moving.n_frames == each["frames"] and moving.size == (400, 400)
        said = each["said"]
        assert said == said.lower() and said.replace("'", "").replace(" ", "").isalnum()
        assert [word for word, *_ in each["words"]] == said.split()
        assert each["to"] - each["from"] == pytest.approx(each["frames"] / FPS, abs=0.1)


@pytest.mark.parametrize("variant", [v for v in VARIANTS if v != "write"])
def test_the_list_holds_distinct_phrases_and_the_shown_one(variant):
    env = LipReadNASA(**VARIANTS[variant])
    for seed in range(5):
        video, info = env.reset(seed=seed)
        listed = info["sentences"]
        assert len(listed) == len(set(listed)) == VARIANTS[variant]["choices"]
        assert env.clip["said"] == listed[env.said] and len(video) == env.clip["frames"]


def test_same_length_lists_keep_the_clip_length_from_settling_it():
    frames = {each["said"]: each["frames"] for each in library()}
    spread = {True: [], False: []}
    for alike, wide in spread.items():
        env = LipReadNASA(choices=8, alike=alike)
        for seed in range(30):
            listed = env.reset(seed=seed)[1]["sentences"]
            wide.append(np.ptp([frames[each] for each in listed]))
    assert np.mean(spread[True]) < np.mean(spread[False]) / 2


def test_the_list_alone_does_not_point_to_the_clip():
    rng = np.random.default_rng(5)
    places, middles, trials = Counter(), 0, 3000
    clips = library()
    for _ in range(trials):
        listed, said = candidates(rng, 8, True)
        places[said] += 1
        lengths = sorted(clips[n]["frames"] for n in listed)
        middles += clips[listed[said]]["frames"] in lengths[3:5]
    assert max(places.values()) < trials / 8 * 1.25
    # Naming a phrase of middling length wins no more often than chance allows.
    assert middles / trials < 0.36


def test_answers_are_graded_once_and_must_be_on_the_list():
    env = gym.make("Whim/LipReadNASA-v0", choices=4, alike=False).unwrapped
    with pytest.raises(RuntimeError):
        env.step(0)
    env.reset(seed=2)
    for wrong in (4, -1, 1.0, True, "1", None):
        with pytest.raises(ValueError):
            env.step(wrong)
    _, reward, ended, cut, verdict = env.step(env.said)
    assert reward == 1.0 and ended and not cut and verdict["success"]
    assert verdict["said"] == verdict["picked"]
    with pytest.raises(RuntimeError):
        env.step(0)
    miss = replay(2, (env.said + 1) % 4, choices=4, alike=False)
    assert not miss["success"] and miss["said"] == verdict["said"]


def test_settings_are_checked():
    for choices in (1, 17, 2.0, True):
        with pytest.raises(ValueError):
            LipReadNASA(choices=choices)


def test_written_words_are_scored_by_the_share_that_match():
    env = gym.make("Whim/LipReadNASA-v0", write=True).unwrapped
    video, info = env.reset(seed=4)
    assert set(info) == {"statement", "frames", "fps"} and len(video) == info["frames"]
    said = env.clip["said"]
    assert said not in info["statement"]
    for wrong in (3, None, "", "   ", "a" * 301, ["a"]):
        with pytest.raises(ValueError):
            env.step(wrong)
    _, reward, ended, _, verdict = env.step(said.upper() + "!")
    assert reward == 1.0 and ended and verdict["success"] and verdict["said"] == said
    words = said.split()
    half = replay(4, " ".join(words[: len(words) // 2]), write=True)
    assert 0 < half["share"] < 1 and not half["success"]
    assert replay(4, "nothing like it", write=True)["share"] < 0.5
    shown = {LipReadNASA(write=True).reset(seed=s)[1]["frames"] for s in range(8)}
    assert len(shown) > 2
