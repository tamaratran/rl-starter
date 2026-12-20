import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.eyeread import VARIANTS, EyeRead, replay
from worlds.eyeread.film import pictures


def make(**kwargs):
    return gym.make("Whim/EyeRead-v0", **kwargs).unwrapped


def test_wrong_page_loses_and_answers_are_checked():
    env = make()
    env.reset(seed=0)
    wrong = (env.read + 1) % env.pages
    for bad in (True, 1.0, 6):
        with pytest.raises(ValueError):
            env.step(bad)
    *_, verdict = env.step(wrong)
    assert not verdict["success"] and verdict["picked"] != verdict["page"] == 6
    with pytest.raises(RuntimeError):
        env.step(0)
    assert replay(0, wrong, **VARIANTS["real-srijit"]) == verdict
    with pytest.raises(ValueError):
        EyeRead(pages=1)


def test_fewer_candidates_always_hold_the_page_read():
    for seed in range(8):
        env = make(pages=3)
        _, info = env.reset(seed=seed)
        assert len(info["numbers"]) == 3 and info["numbers"][env.read] == 6


def test_benchmark_sends_pages_then_frames_and_refuses_other_numbers(monkeypatch):
    from worlds.bench import extra

    asked = []

    def ask(name, prompt, image, schema, cache, budget=16384):
        asked.append(image)
        return {"proposal": {"page": 6}}

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, saved = extra.eyeread("x:y", None, "real-srijit", 0)
    assert (score, reason, saved) == (1.0, "named the page", {"picked": 6})
    assert len(asked[0]) == 6 + 72
    for bad in (1.0, 1, True):
        monkeypatch.setattr(
            extra, "ask", lambda *a, bad=bad, **k: {"proposal": {"page": bad}}
        )
        assert extra.eyeread("x:y", None, "real-srijit", 0)[:2] == (
            0.0,
            "named no page",
        )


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
