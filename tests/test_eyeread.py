from itertools import pairwise

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.eyeread import VARIANTS, EyeRead, read, replay, shape, spans, typeset
from worlds.eyeread.film import pictures
from worlds.eyeread.solver import follow, layout, track, watch


def make(**kwargs):
    return gym.make("Whim/EyeRead-v0", **kwargs).unwrapped


@pytest.fixture(scope="module")
def readings():
    """Three readings of the easiest setting: a clip takes seconds to render."""
    env = make(**VARIANTS["4pages"])
    taken = []
    for seed in range(3):
        video, info = env.reset(seed=seed)
        taken.append(
            (video, info, env.read, env.gaze, [spans(page) for page in env.book])
        )
    return taken


def test_reference_watcher_names_most_pages_from_the_pictures(readings):
    right = [follow(video, info["pages"]) == read for video, info, read, *_ in readings]
    assert sum(right) >= 2  # one in four by chance


def test_same_seed_gives_the_same_clip(readings):
    video, info, read, *_ = readings[1]
    env = make(**VARIANTS["4pages"])
    again, _ = env.reset(seed=1)
    assert np.array_equal(video, again) and env.read == read
    assert set(info) == {"statement", "pages", "numbers", "frames", "fps"}
    assert info["frames"] == len(video) and len(info["pages"]) == 4
    assert info["numbers"] == list(range(info["numbers"][0], info["numbers"][0] + 4))
    assert video.shape[1:] == (360, 640, 3)
    assert not np.array_equal(
        readings[0][0][0], video[0]
    )  # another reader, another room


def test_eyes_are_followed_across_the_page_and_blinks_hide_them(readings):
    for video, info, _, gaze, lines in readings:
        when, seen = watch(video)
        assert len(when) > 0.7 * len(video)
        reading = ~np.isnan(gaze[when, 0])
        assert np.corrcoef(seen[reading], gaze[when, 0][reading])[0, 1] > 0.9
        assert np.abs(np.array(layout(info["pages"][2])) - lines[2]).max() < 0.01
    assert any(
        len(track(video)) > sum(s is not None for s in track(video))
        for video, *_ in readings[:1]
    )


def test_reading_goes_down_the_page_and_sometimes_back_along_a_line(readings):
    chosen, _ = typeset(np.random.default_rng(0), 4, 14)
    stops = read(np.random.default_rng(0), chosen[0], 0.27)
    rows = [down for _, _, down, _ in stops]
    assert rows == sorted(rows) and len(set(rows)) == 14
    steps = [b[1] - a[1] for a, b in pairwise(stops) if a[2] == b[2]]
    assert min(steps) < 0 < max(steps)
    assert {kind for *_, kind in stops} >= {"word", "back", "short"}
    shapes = [shape(page) for page in chosen]
    assert len({tuple(each) for each in shapes}) == 4


def test_wrong_page_loses_and_the_board_shows_both_pages():
    env = make(**VARIANTS["4pages"])
    env.reset(seed=2)
    before = env.render()
    wrong = (env.read + 1) % env.pages
    _, reward, ended, _, verdict = env.step(wrong)
    assert (reward, ended, verdict["success"]) == (0.0, True, False)
    assert verdict["page"] == env.numbers[env.read] != verdict["picked"]
    assert env.render().shape != before.shape or not np.array_equal(
        before, env.render()
    )
    with pytest.raises(RuntimeError):
        env.step(0)
    assert replay(2, env.read, **VARIANTS["4pages"])["success"]


def test_settings_and_answers_are_checked():
    with pytest.raises(ValueError):
        EyeRead(pages=1)
    with pytest.raises(ValueError):
        EyeRead(zoom=5)
    env = make(pages=2, lines=8, pace=0.18)
    env.reset(seed=0)
    for bad in (True, 1.0, 2):
        with pytest.raises(ValueError):
            env.step(bad)


def test_film_holds_the_verdict_and_refuses_a_changed_score():
    env = EyeRead(**VARIANTS["4pages"])
    video, info = env.reset(seed=0)
    row = {"seed": 0, "variant": "4pages", "score": 1.0}
    row["picked"] = info["numbers"][env.read]
    assert len(list(pictures(row, "m"))) == len(video) + 3 + 9
    with pytest.raises(ValueError):
        list(pictures(row | {"score": 0.0}, "m"))
    blank = {"seed": 0, "variant": "4pages", "score": 0.0, "reason": "named no page"}
    assert len(list(pictures(blank, "m"))) == len(video) + 3 + 9


def test_benchmark_sends_pages_then_frames_and_refuses_other_numbers(monkeypatch):
    from worlds.bench import extra

    env = EyeRead(**VARIANTS["4pages"])
    video, info = env.reset(seed=0)
    asked = []

    def ask(name, prompt, image, schema, cache, budget=16384):
        asked.append(image)
        return {"proposal": {"page": info["numbers"][env.read]}}

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, saved = extra.eyeread("x:y", None, "4pages", 0)
    assert (score, reason) == (1.0, "named the page")
    assert saved == {"picked": info["numbers"][env.read]}
    assert len(asked[0]) == 4 + len(video)
    for bad in (1.0, info["numbers"][0] - 1, True):
        monkeypatch.setattr(
            extra, "ask", lambda *a, bad=bad, **k: {"proposal": {"page": bad}}
        )
        assert extra.eyeread("x:y", None, "4pages", 0)[:2] == (0.0, "named no page")


def test_real_srijit_clip_grades_page_6_and_films():
    env = make(**VARIANTS["real-srijit"])
    video, info = env.reset(seed=0)
    assert video.shape == (72, 360, 640, 3)
    assert info["numbers"] == [2, 3, 4, 5, 6, 7]
    assert info["numbers"][env.read] == 6
    assert info["pages"].shape[0] == 6
    _, reward, ended, _, verdict = env.step(env.read)
    assert (reward, ended, verdict["success"], verdict["page"]) == (1.0, True, True, 6)
    board = env.render()
    assert board.shape == (360, 640, 3)
    row = {"seed": 0, "variant": "real-srijit", "picked": 6, "score": 1.0}
    assert len(list(pictures(row, "m"))) == len(video) + info["fps"] * 4
    with pytest.raises(ValueError):
        EyeRead(clip="unknown")
