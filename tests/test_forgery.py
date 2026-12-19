import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.forgery import CLEAR, MARGIN, SIZES, Forgery, replay
from worlds.forgery.gallery import CORNERS, PAINTINGS, H, W, canvas, change, shows


def test_every_painting_fills_the_canvas():
    assert len(PAINTINGS) == 9
    assert all(canvas(name).shape == (H, W, 3) for name in PAINTINGS)


@pytest.mark.parametrize(("changes", "size"), extra.FORGERIES)
def test_changes_show_keep_apart_and_stay_on_the_canvas(changes, size):
    env = gym.make("Whim/Forgery-v0", changes=changes, size=size).unwrapped
    for seed in range(4):
        picture, info = env.reset(seed=seed)
        assert picture.shape == (1526, 1060, 3) and info["changes"] == changes
        before = canvas(env.painting)
        for n, spot in enumerate(env.spots):
            assert SIZES[size][0] <= spot["r"] <= SIZES[size][1]
            after = before.copy()
            change(after, spot)
            assert shows(before, after, spot) >= CLEAR
            # Nothing outside the patch moved.
            after[spot["y"] - spot["r"] :, spot["x"] - spot["r"] :][
                : 2 * spot["r"] + 1, : 2 * spot["r"] + 1
            ] = 0
            kept = before.copy()
            kept[spot["y"] - spot["r"] :, spot["x"] - spot["r"] :][
                : 2 * spot["r"] + 1, : 2 * spot["r"] + 1
            ] = 0
            assert np.array_equal(after, kept)
            for other in env.spots[n + 1 :]:
                gap = np.hypot(spot["x"] - other["x"], spot["y"] - other["y"])
                assert gap > spot["r"] + other["r"] + 2 * MARGIN


def test_the_copy_differs_everywhere_but_most_where_it_was_changed():
    env = Forgery(changes=3, size="large")
    picture, _ = env.reset(seed=2)
    (ax, ay), (bx, by) = CORNERS
    top = picture[ay : ay + H, ax : ax + W].astype(int)
    bottom = picture[by : by + H, bx : bx + W].astype(int)
    gap = np.abs(top - bottom).mean(axis=2)
    assert (gap > 0).mean() > 0.9  # no pixel-for-pixel match to lean on
    plain = np.median(gap)
    for spot in env.spots:
        r = spot["r"] // 2
        inside = gap[spot["y"] - r : spot["y"] + r, spot["x"] - r : spot["x"] + r]
        assert inside.mean() > 3 * plain


def test_marks_win_only_when_all_are_found_and_none_is_wrong():
    env = Forgery(changes=3, size="small")
    env.reset(seed=5)
    key = env.reference()
    *_, info = env.step(key)
    assert info["success"] and info["reason"] == "found every change"
    with pytest.raises(RuntimeError):
        env.step(key)
    # On the original instead, and at the edge of the allowance.
    (ax, ay), (bx, by) = CORNERS
    edge = [
        (x - bx + ax + s["r"] + MARGIN, y - by + ay)
        for (x, y), s in zip(key, env.spots)
    ]
    assert replay(5, 3, "small", edge) == (1.0, info)
    past = [(key[0][0] + env.spots[0]["r"] + MARGIN + 1, key[0][1]), *key[1:]]
    reward, info = replay(5, 3, "small", past)
    assert reward == 0 and info["reason"] == "missed 1, 1 wrong"
    reward, info = replay(5, 3, "small", [*key, (5, 5)])
    assert reward == 0 and (info["found"], info["wrong"]) == (3, 1)
    assert replay(5, 3, "small", key[:2])[1]["reason"] == "missed 1, 0 wrong"
    assert replay(5, 3, "small", [])[1]["reason"] == "marked nothing"
    assert replay(5, 3, "small", [*key, key[0]])[0] == 1  # twice on one change is fine


def test_bad_settings_are_refused():
    with pytest.raises(ValueError, match="1 to 12"):
        Forgery(changes=0)
    with pytest.raises(ValueError, match="size"):
        Forgery(size="huge")


def test_model_marks_are_graded_by_the_simulator(monkeypatch, tmp_path):
    env = Forgery(changes=3, size="large")
    env.reset(seed=1)
    key = [list(mark) for mark in env.reference()]
    replies = iter([key, key[:2], "nowhere", [[5000, 5]], key + [[5, 5]]])
    seen = []

    def ask(model, prompt, image, schema, cache):
        seen.append((prompt, image.size))
        return {"proposal": {"marks": next(replies)}}

    monkeypatch.setattr(extra, "ask", ask)
    play = lambda: extra.forgery("m", tmp_path, 3, "large", 1)[:2]
    assert play() == (1.0, "found every change")
    assert play() == (0.0, "missed 1, 0 wrong")
    assert play() == (0.0, "sent no marks")
    assert play() == (0.0, "sent no marks")
    assert play() == (0.0, "missed 0, 1 wrong")
    assert seen[0][1] == (1060, 1526) and "exactly 3 places" in seen[0][0]
    names = [(job[0], job[1]) for job in extra.jobs(None)]
    assert names.count(("forgery", "8-tiny")) == 6


def test_the_most_and_largest_changes_always_fit():
    env = Forgery(changes=12, size="large")
    for seed in range(8):
        env.reset(seed=seed)
        assert len(env.spots) == 12
