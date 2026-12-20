from collections import Counter

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.lipread import (
    ANIMALS,
    CLOSE,
    PHRASES,
    SHAPES,
    VARIANTS,
    LipRead,
    apart,
    candidates,
    chart,
    lexicon,
    looks,
    perform,
    replay,
)
from worlds.lipread.solver import POSE, distance, expected, follow, posed


def test_a_seed_films_the_same_clip_and_list():
    first, second = LipRead(), LipRead()
    video, info = first.reset(seed=3)
    again, same = second.reset(seed=3)
    assert np.array_equal(video, again)
    assert info["sentences"] == same["sentences"] and first.said == second.said
    assert video.dtype == np.uint8 and video.shape[1:] == (400, 400, 3)
    assert info["frames"] == len(video) and info["fps"] == 12
    assert first.observation_space.contains(video)
    other, _ = second.reset(seed=4)
    assert other.shape != video.shape or not np.array_equal(other, video)


def test_every_word_has_its_sounds_and_every_sound_a_shape():
    for group in (*PHRASES, *CLOSE):
        for phrase in group:
            assert looks(phrase)
    assert all(
        word in lexicon()
        for group in (*PHRASES, *CLOSE)
        for p in group
        for word in p.split()
    )
    assert looks("my mother")[:3] == looks("my brother")[:3]
    assert looks("my")[0] == looks("boy")[0] == looks("pond")[0] == "p b m"
    assert looks("fat")[0] == looks("vet")[0] == "f v"


@pytest.mark.parametrize("variant", VARIANTS)
def test_the_list_holds_distinct_sentences_that_look_different(variant):
    setting = VARIANTS[variant]
    env = LipRead(**setting)
    for seed in range(4):
        _, info = env.reset(seed=seed)
        sentences = info["sentences"]
        assert len(set(sentences)) == len(sentences) == setting["choices"]
        said = sentences[env.said]
        for n, each in enumerate(sentences):
            if n != env.said:
                assert apart(said, each) >= (1 if env.near else 3)
        assert "said" not in info and said not in info["statement"]


def test_the_mouth_starts_shut_opens_for_the_sentence_and_ends_shut():
    env = LipRead(animal="cow")
    video, _ = env.reset(seed=1)
    opened = np.array([move["open"] for move in env.moves])
    assert opened[0] == 0 and opened[-1] == 0 and opened.max() > 0.4
    busiest = int(np.argmax(opened))
    still = np.abs(video[1].astype(int) - video[0]).mean()
    assert np.abs(video[busiest].astype(int) - video[0]).mean() > 1.5 * still
    assert len(env.words) == len(env.sentences[env.said].split())


def test_only_a_restless_animal_chews():
    calm, restless = LipRead(restless=False), LipRead(restless=True)
    calm.reset(seed=0)
    assert all(move["slide"] == 0 for move in calm.moves)
    assert any(
        any(move["slide"] for move in restless.moves)
        for seed in range(4)
        if restless.reset(seed=seed)
    )


def test_each_animal_has_a_chart_of_every_shape():
    for animal in ANIMALS:
        sheet = chart(animal)
        assert sheet.shape == (3 * 226, 1000, 3)
        tiles = [sheet[26:226, n * 200 : n * 200 + 200].astype(int) for n in range(5)]
        assert np.abs(tiles[2] - tiles[0]).mean() > 0.5  # f v differs from shut
    assert len(SHAPES) == 14


def test_grading_and_bad_answers():
    env = LipRead(choices=4, alike=0)
    with pytest.raises(RuntimeError):
        env.step(0)
    env.reset(seed=2)
    for bad in (4, -1, True, 1.0, "1", None, [0]):
        with pytest.raises(ValueError):
            env.step(bad)
    *_, reward, ended, cut, verdict = env.step(env.said)
    assert reward == 1.0 and ended and not cut and verdict["success"]
    assert verdict["said"] == verdict["picked"]
    with pytest.raises(RuntimeError):
        env.step(0)
    wrong = (env.said + 1) % 4
    assert replay(2, wrong, choices=4, alike=0)["success"] is False
    assert replay(2, env.said, choices=4, alike=0)["success"] is True
    with pytest.raises(ValueError):
        LipRead(choices=1)
    assert len(LipRead(choices=14, alike=3).reset(seed=0)[1]["sentences"]) == 14
    with pytest.raises(ValueError):
        LipRead(choices=15, alike=3)
    with pytest.raises(ValueError):
        LipRead(animal="horse")


def test_the_sentence_can_be_read_from_the_mouth():
    """How far the mouth opens, frame by frame, is enough to name most easy sentences."""
    env = gym.make("Whim/LipRead-v0", **VARIANTS["4-different"]).unwrapped
    known = watched = 0
    for seed in range(8):
        video, info = env.reset(seed=seed)
        opened = np.array([move["open"] for move in env.moves])
        fits = [distance(opened / opened.max(), expected(s)) for s in info["sentences"]]
        known += int(np.argmin(fits)) == env.said
        watched += follow(video, info["sentences"]) == env.said
    assert known >= 7
    assert watched >= 3  # chance is 2 of 8


@pytest.mark.parametrize("variant", VARIANTS)
def test_the_list_alone_does_not_point_to_the_sentence(variant):
    """Naming the sentence that shares most words with the rest does no better than chance."""
    setting = VARIANTS[variant]
    hits = 0
    for seed in range(120):
        sentences, said = candidates(
            np.random.default_rng(seed),
            setting["choices"],
            setting["alike"],
            setting.get("close", False),
        )
        count = Counter(word for each in sentences for word in set(each.split()))
        middle = max(
            range(len(sentences)),
            key=lambda n: sum(count[word] for word in sentences[n].split()),
        )
        hits += middle == said
    assert hits <= 2.5 * 120 / setting["choices"]


def test_look_alike_phrases_differ_by_a_shape_or_two():
    for group, plain in zip(CLOSE, PHRASES):
        assert len({looks(phrase) for phrase in group}) == len(group) >= 16
        gaps = [apart(a, b) for n, a in enumerate(group) for b in group[:n]]
        assert max(gaps) <= 4 and np.mean(gaps) < 2.6
        assert np.mean(gaps) < np.mean(
            [apart(a, b) for n, a in enumerate(plain) for b in plain[:n]]
        )
    env = LipRead(**VARIANTS["12-look-alike"])
    _, info = env.reset(seed=0)
    assert "mumbles" in info["statement"]
    assert "look much alike" in info["statement"]
    assert "mumbles" not in LipRead().reset(seed=0)[1]["statement"]
    only = LipRead(choices=4, alike=0, mumble=True).reset(seed=0)[1]["statement"]
    assert "mumbles" in only and "look much alike" not in only
    with pytest.raises(ValueError):
        LipRead(choices=16, alike=3)
    assert LipRead(choices=16, alike=3, close=True).reset(seed=0)


def test_a_mumbling_mouth_opens_half_as_far_and_can_still_be_read():
    """Given the true mouth shapes, look-alike sentences are told apart far above chance."""
    loud = max(
        m["open"] for m in perform(np.random.default_rng(5), "the vet ate", False)[0]
    )
    soft = max(
        m["open"]
        for m in perform(np.random.default_rng(5), "the vet ate", False, True)[0]
    )
    assert soft == pytest.approx(loud / 2, rel=0.05)
    read = 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        sentences, said = candidates(rng, 12, 3, True)
        moves, _ = perform(rng, sentences[said], True, True)
        seen = np.array([[move[name] for name in POSE] for move in moves])
        fits = [distance(seen, posed(each, 0.45)) for each in sentences]
        read += int(np.argmin(fits)) == said
    assert read >= 12  # chance is 2.5 of 30
