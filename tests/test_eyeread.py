from itertools import pairwise

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.eyeread import VARIANTS, EyeRead, read, replay, spans
from worlds.eyeread.film import pictures
from worlds.eyeread.solver import follow, gaze, layout


def make(**kwargs):
    return gym.make("Whim/EyeRead-v0", **kwargs).unwrapped


@pytest.mark.parametrize("variant", VARIANTS)
def test_reference_watcher_names_the_page_from_the_pictures(variant):
    env = make(**VARIANTS[variant])
    for seed in range(4):
        video, info = env.reset(seed=seed)
        *_, verdict = env.step(follow(video, info["pages"]))
        assert verdict["success"]


def test_same_seed_gives_the_same_clip_and_seeds_spread_the_page():
    env = make()
    first, info = env.reset(seed=3)
    again, _ = env.reset(seed=3)
    assert np.array_equal(first, again)
    assert set(info) == {"statement", "pages", "numbers", "frames", "fps"}
    assert info["frames"] == len(first) and len(info["pages"]) == 6
    assert info["numbers"] == list(range(info["numbers"][0], info["numbers"][0] + 6))
    read_pages = set()
    for seed in range(40):
        env.reset(seed=seed)
        read_pages.add(env.read)
    assert read_pages == set(range(6))


def test_eyes_are_read_back_from_a_frame_and_a_blink_hides_them():
    env = make(blink=0)
    video, info = env.reset(seed=1)
    seen = np.array([gaze(frame) for frame in video])
    assert (np.abs(seen - env.gaze).max(axis=0) < (0.03, 0.07)).all()
    assert np.abs(np.array(layout(info["pages"][2])) - spans(env.book[2])).max() < 0.01
    env = make(blink=0.2)
    video, _ = env.reset(seed=1)
    assert any(gaze(frame) is None for frame in video)


def test_reading_goes_down_the_page_and_sometimes_back_along_a_line():
    env = make()
    env.reset(seed=0)
    stops = read(np.random.default_rng(0), spans(env.book[0]), 0.27)
    rows = [down for _, _, down in stops]
    assert rows == sorted(rows) and len(set(rows)) == len(spans(env.book[0]))
    steps = [b[1] - a[1] for a, b in pairwise(stops) if a[2] == b[2]]
    assert min(steps) < 0 < max(steps)


def test_wrong_page_loses_and_the_board_shows_both_pages():
    env = make()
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
    assert replay(2, env.read)["success"]


def test_settings_and_answers_are_checked():
    with pytest.raises(ValueError):
        EyeRead(pages=1)
    with pytest.raises(ValueError):
        EyeRead(noise=1)
    env = make()
    env.reset(seed=0)
    for bad in (True, 1.0, 6):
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
