import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.cups import HEIGHT, WIDTH, Cups, places, replay, schedule, shoot
from worlds.cups.film import pictures, trick


def table(seed=0, **kwargs):
    env = gym.make("Whim/Cups-v0", **kwargs).unwrapped
    video, info = env.reset(seed=seed)
    return env, video, info


def yellow(frame):
    red, green, blue = frame.astype(int).transpose(2, 0, 1)
    return int(((red > 150) & (green > 0.75 * red) & (blue < 0.35 * red)).sum())


def test_same_seed_gives_the_same_video_and_other_seeds_differ():
    _, first, _ = table(3)
    _, again, _ = table(3)
    _, other, _ = table(4)
    assert np.array_equal(first, again)
    assert first.shape[1:] == (HEIGHT, WIDTH, 3) and first.dtype == np.uint8
    assert not np.array_equal(first, other)


def test_ball_is_shown_only_at_the_start():
    _, video, info = table(1)
    assert info["frames"] == len(video)
    assert yellow(video[0]) > 100
    assert all(yellow(frame) == 0 for frame in video[4:])


def test_the_ball_follows_its_cup_through_swaps_cycles_doubles_and_fakeouts():
    frames, order = shoot(
        range(5),
        [
            ("swap", 0, 2, 1),
            ("fakeout", 2, 4, 0),
            ("double", 0, 1, 2, 3, 1),
            ("cycle", 1, 3, 4, 0),
            ("feint", 4, 1),
        ],
        2,
        target=0,
    )
    # Start: [0, 1, 2, 3, 4]
    # swap 0<->2: [2, 1, 0, 3, 4]
    # fakeout 2<->4: unchanged
    # double 0<->1, 2<->3: [1, 2, 3, 0, 4]
    # cycle 1->3->4->1: pos1=old4=4, pos3=old1=2, pos4=old3=0 => [1, 4, 3, 2, 0]
    assert order == [1, 4, 3, 2, 0]
    assert len(frames) == 6 + 5 * 2


def test_a_hand_hides_a_resting_cup_during_a_swap():
    still = shoot(range(5), [(0, 0, 1)], 2, target=4)[0][4]
    moving = shoot(range(5), [(0, 4, 0)], 4, target=4)[0][6]
    x = places(5)[2]
    cup = slice(140, 190), slice(x - 15, x + 15)
    assert not np.array_equal(still[cup], moving[cup])


def test_right_place_wins_and_wrong_place_loses():
    env, _, _ = table(2)
    *_, reward, ended, _, verdict = env.step(env.place)
    assert reward == 1.0 and ended and verdict["reason"] == "found the ball"
    assert yellow(env.render()) > 100
    env, _, _ = table(2)
    *_, verdict = env.step((env.place + 1) % env.cups)
    assert not verdict["success"] and verdict["reason"] == "lifted an empty cup"
    for picked in range(env.cups):  # no arm may cover the ball
        env.verdict["picked"] = picked
        assert yellow(env.render()) > 100
    assert verdict == replay(2, verdict["picked"])


def test_places_are_spread_and_every_seed_has_a_feint_or_a_swap():
    ends = {table(seed)[0].place for seed in range(40)}
    assert ends == set(range(7))
    beats = schedule(np.random.default_rng(0), 7, 200, pace=2)
    kinds = {beat[0] for beat in beats}
    assert {"swap", "double", "cycle", "fakeout"} <= kinds
    deceptive = [beat for beat in beats if beat[0] in ("feint", "fakeout")]
    assert len(deceptive) == 50 and len(beats) == 250


def test_bad_settings_and_actions_are_refused():
    with pytest.raises(ValueError):
        Cups(cups=8)
    with pytest.raises(ValueError):
        Cups(pace=0)
    env, _, _ = table()
    for bad in (7, -1, 1.0, True):
        with pytest.raises(ValueError):
            env.step(bad)
    env.step(0)
    with pytest.raises(RuntimeError):
        env.step(0)
    with pytest.raises(RuntimeError):
        Cups().step(0)


def test_statement_does_not_give_the_place_away():
    _, _, info = table(5)
    assert set(info) == {"statement", "cups", "frames", "fps"}


def test_film_refuses_a_row_whose_score_disagrees():
    env, _, _ = table(0)
    row = {"seed": 0, "variant": "7cups-24swaps", "picked": env.place, "score": 0.0}
    with pytest.raises(ValueError):
        list(pictures(row, "x"))
    row["score"] = 1.0
    assert len(list(pictures(row, "x"))) > 60
    assert trick("3cups-6swaps") == {"cups": 3, "swaps": 6, "pace": 4}
    assert trick("7cups-24swaps") == {"cups": 7, "swaps": 24, "pace": 2}
    assert trick("7cups-48swaps")["pace"] == 1


def test_a_decimal_answer_is_no_answer_in_the_benchmark(tmp_path, monkeypatch):
    from worlds.bench import extra

    reply = {"proposal": {"place": 1.0}}
    monkeypatch.setattr(extra, "ask", lambda *a, **k: reply)
    score, reason, _, saved = extra.cups(
        "x:y", tmp_path, {"cups": 3, "swaps": 2, "pace": 2}, 0
    )
    assert (score, reason, saved) == (0.0, "named no place", {})


@pytest.mark.parametrize(
    ("clip", "expected_cups", "expected_place"),
    [("cat-r1", 3, 1), ("cat-r2", 3, 1), ("cat-r3", 4, 0)],
)
def test_real_cat_clips_grade_and_film(clip, expected_cups, expected_place):
    env, video, info = table(0, clip=clip)
    assert info["cups"] == expected_cups
    assert info["fps"] == 8
    assert video.shape[1:] == (HEIGHT, WIDTH, 3)
    assert env.place == expected_place
    _, reward, ended, _, verdict = env.step(expected_place)
    assert (reward, ended, verdict["success"], verdict["place"]) == (
        1.0,
        True,
        True,
        expected_place,
    )
    assert env.render().shape == (HEIGHT, WIDTH, 3)
    row = {
        "seed": 0,
        "variant": f"real-{clip}",
        "picked": expected_place,
        "score": 1.0,
    }
    assert len(list(pictures(row, "m"))) == len(video) + info["fps"] * 3
    with pytest.raises(ValueError):
        Cups(clip="unknown")
