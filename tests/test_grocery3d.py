"""Grocery3D: checkout lanes seen from the shop floor, graded by the simulator alone."""

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.grocery3d import (
    CLOSE,
    LANES,
    LARGE,
    LIMIT,
    LOADS,
    RUSH,
    SLACK,
    STEP,
    Grocery3D,
    replay,
    solve,
    takes,
    wait,
)
from worlds.grocery3d.film import film
from worlds.grocery3d.people import RULES, cast, lane_wait


def test_signs_decide_who_is_served():
    assert takes("cashier", 30, "cash")
    assert takes("express", 10, "cash") and not takes("express", 11, "card")
    assert takes("card", 30, "card") and not takes("card", 6, "cash")
    assert takes("cash", 30, "cash") and not takes("cash", 6, "card")
    assert takes("self", 6, "card") and not takes("self", 6, "cash")
    assert not takes("closed", 6, "card")


def test_wait_adds_up_what_people_brought():
    queue = [{"load": "basket"}, {"load": "full trolley"}, {"load": "half trolley"}]
    assert wait("cashier", queue) == 345
    assert wait("self", queue) == 345 / 4
    assert wait("cashier", []) == 0


@pytest.mark.parametrize("seed", range(25))
def test_every_shop_has_one_answer_and_a_trap(seed):
    env = Grocery3D()
    env.reset(seed=seed)
    kinds = [lane["kind"] for lane in env.lanes]
    assert len(kinds) == LANES and kinds.count("closed") == 1
    assert all(lane["queue"] for lane in env.lanes if lane["kind"] != "closed")
    assert all(
        s["load"] == "basket"
        for lane in env.lanes
        if lane["kind"] == "express"
        for s in lane["queue"]
    )
    waits = env.waits()
    mine = sorted(w for w in waits if w is not None)
    assert mine[0] <= 0.8 * mine[1]
    refused = [
        lane_wait(lane)
        for lane, w in zip(env.lanes, waits)
        if w is None and lane["kind"] != "closed"
    ]
    assert min(refused) < mine[0]


@pytest.mark.parametrize("seed", range(10))
def test_reference_shopper_wins_and_replays(seed):
    env = Grocery3D()
    env.reset(seed=seed)
    actions = solve(env)
    frame, info = replay(seed, actions)
    assert info["success"] and info["reason"] == "fastest lane"
    again, same = replay(seed, [Grocery3D.MOVES[a] for a in actions])
    assert same == info and np.array_equal(frame, again)


def test_wrong_lanes_are_named():
    env = Grocery3D()
    seen = set()
    for seed in range(40):
        for lane in range(LANES):
            env.reset(seed=seed)
            env.at = lane
            *_, done, _, info = env.step(2)
            assert done and info["joined"] == lane + 1
            seen.add(info["reason"])
    assert seen == {
        "fastest lane",
        "slower lane",
        "lane will not serve you",
        "lane closed",
    }


def test_view_moves_with_you_and_walls_stop_you():
    env = Grocery3D()
    first, _ = env.reset(seed=3)
    env.at = 0
    edge = env.render()
    stay, _, done, _, _ = env.step(0)
    assert not done and np.array_equal(edge, stay)
    moved, *_ = env.step(1)
    assert not np.array_equal(edge, moved)
    assert first.shape == env.observation_space.shape


def test_wandering_ends_in_the_lane_you_are_at():
    env = Grocery3D()
    env.reset(seed=0)
    for _ in range(LIMIT - 1):
        *_, done, _, info = env.step(0)
        assert not done
    *_, done, _, info = env.step(0)
    assert done and info["joined"] == 1
    with pytest.raises(RuntimeError):
        env.step(0)


def test_gym_make_and_bad_action():
    env = gym.make("Whim/Grocery3D-v0")
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.unwrapped.step(3)
    assert set(LOADS) == {"basket", "half trolley", "full trolley"}


def test_model_sees_only_the_picture(monkeypatch):
    env = Grocery3D(**RUSH)
    env.reset(seed=1)
    script = iter(Grocery3D.MOVES[a] for a in solve(env))
    prompts = []

    def ask(model, prompt, image, schema, cache, **_):
        prompts.append(prompt)
        views = image if isinstance(image, list) else [image]
        assert len(views) <= len(prompts)
        assert all(view.size == (960, 540) for view in views)
        assert RULES in prompt
        assert schema["properties"]["move"]["enum"] == ["left", "right", "join"]
        return {
            "proposal": {"move": next(script)},
            "request_hash": "h",
            "input_tokens": 1,
            "output_tokens": 1,
            "cost": 0.0,
            "seconds": 0.0,
        }

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, more = extra.grocery3d("m", None, 1)
    assert score == 1.0 and reason == "fastest lane"
    assert more["actions"][-1] == "join"
    kinds = ("EXPRESS", "CLOSED", "CASH ONLY", "CARD ONLY", 'trolley"')
    assert not any(k in p for p in prompts for k in kinds)

    monkeypatch.setattr(
        extra, "ask", lambda *a, **k: ask(*a, **k) | {"proposal": {"move": "up"}}
    )
    prompts.clear()
    script = iter(["left"])
    score, reason, _, more = extra.grocery3d("m", None, 1)
    assert (score, reason, more["actions"]) == (0.0, "sent no command", [])


def test_revisiting_a_lane_moves_its_picture_to_the_end(monkeypatch):
    env = Grocery3D(**RUSH)
    first, _ = env.reset(seed=0)
    left, *_ = env.step(0)
    env.step(1)
    right, *_ = env.step(1)
    orders = iter(
        [
            [first],
            [first, left],
            [left, first],
            [left, first, right],
            [left, right, first],
        ]
    )
    moves = iter(["left", "right", "right", "left", "join"])

    def ask(model, prompt, image, schema, cache):
        views = image if isinstance(image, list) else [image]
        for picture, expected in zip(views, next(orders), strict=True):
            assert np.array_equal(picture, expected)
        return {
            "proposal": {"move": next(moves)},
            "request_hash": "h",
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0.0,
            "seconds": 0.0,
        }

    monkeypatch.setattr(extra, "ask", ask)
    *_, saved = extra.grocery3d("m", None, 0)
    assert saved["actions"] == ["left", "right", "right", "left", "join"]


@pytest.mark.parametrize("size", [{}, RUSH])
def test_film_refuses_a_score_that_does_not_replay(tmp_path, size):
    env = Grocery3D(**size)
    env.reset(seed=0)
    actions = [Grocery3D.MOVES[a] for a in solve(env)]
    row = {"seed": 0, "actions": actions, "score": 0.0, "reason": "slower lane"}
    row["size"] = size
    with pytest.raises(ValueError):
        film(row, "m", tmp_path / "a.mp4")
    assert not (tmp_path / "a.mp4").exists()
    path = film(row | {"score": 1.0, "reason": "fastest lane"}, "m", tmp_path / "a.mp4")
    assert path.stat().st_size > 1000


def test_film_of_a_shop_with_no_command_names_no_lane(tmp_path, monkeypatch):
    import worlds.grocery3d.film as module

    notes = []
    monkeypatch.setattr(
        module, "chip", lambda image, x, y, note, **_: notes.append(note)
    )
    row = {"seed": 0, "actions": [], "score": 0.0, "reason": "sent no command"}
    assert film(row, "Test", tmp_path / "shop.mp4").exists()
    assert notes[-1] == "Sent no command"


def test_real_peak_clip_grades_and_films(tmp_path, monkeypatch):
    env = gym.make("Whim/Grocery3D-v0", clip="peak").unwrapped
    video, info = env.reset(seed=0)
    assert info["lanes"] == 2
    assert info["fps"] == 2
    assert video.shape == (24, 360, 640, 3)
    assert np.array_equal(env.render(), video[-1])
    obs, reward, done, _, verdict = env.step(0)
    assert (reward, done, verdict["success"], verdict["joined"], verdict["reason"]) == (
        1.0,
        True,
        True,
        1,
        "fastest lane",
    )
    assert obs.shape == env.observation_space.shape
    assert env.render().shape == (360, 640, 3)
    assert not np.array_equal(env.render(), video[-1])

    env.reset(seed=0)
    _, reward, done, _, verdict = env.step(1)
    assert (reward, done, verdict["success"], verdict["joined"], verdict["reason"]) == (
        0.0,
        True,
        False,
        2,
        "slower lane",
    )

    with pytest.raises(ValueError):
        Grocery3D(clip="unknown")

    row = {
        "seed": 0,
        "variant": "real-peak",
        "picked": 1,
        "score": 1.0,
        "reason": "fastest lane",
    }
    path = film(row, "Test", tmp_path / "peak.mp4")
    assert path.stat().st_size > 1000
    with pytest.raises(ValueError):
        film(row | {"score": 0.0}, "Test", tmp_path / "bad.mp4")

    def fake_ask(model, prompt, images, schema, cache, **_):
        assert len(images) == 24
        assert schema["properties"]["lane"]["type"] == "integer"
        return {
            "proposal": {"lane": 1},
            "request_hash": "h",
            "input_tokens": 1,
            "output_tokens": 1,
            "cost": 0.0,
            "seconds": 0.0,
        }

    monkeypatch.setattr(extra, "ask", fake_ask)
    score, reason, _, more = extra.grocery3d("m", None, 0, clip="peak")
    assert (score, reason, more) == (1.0, "fastest lane", {"picked": 1})


@pytest.mark.parametrize("seed", range(6))
def test_the_longer_row_has_sixteen_lanes_and_one_answer(seed):
    from worlds.grocery3d import KINDS, LARGE

    env = Grocery3D(**LARGE)
    frame, info = env.reset(seed=seed)
    assert frame.shape == (540, 960, 3) and info["moves_left"] == 48
    assert sorted(lane["kind"] for lane in env.lanes) == sorted(KINDS * 2)
    waits = sorted(w for w in env.waits() if w is not None)
    assert waits[0] <= 0.8 * waits[1]
    actions = solve(env)
    assert replay(seed, actions, **LARGE)[1]["success"]
    env.at = 0
    for _ in range(20):  # the far end of the row is the sixteenth lane
        env.step(1)
    assert env.at == 15
    _, _, done, _, info = env.step(2)
    assert done and info["joined"] == 16


def test_lanes_come_in_whole_sets():
    with pytest.raises(ValueError):
        Grocery3D(lanes=12)


def test_the_longer_bench_shop_saves_its_size(monkeypatch):
    from worlds.grocery3d import LARGE

    def ask(model, prompt, image, schema, cache):
        assert "row of sixteen checkout" in prompt and "after 48 more" in prompt
        assert "Each self-checkout lane" in prompt and "too long to see" in prompt
        return {
            "proposal": {"move": "join"},
            "request_hash": "h",
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0.0,
            "seconds": 0.0,
        }

    monkeypatch.setattr(extra, "ask", ask)
    *_, saved = extra.grocery3d("m", None, 0, large=True)
    assert saved == {
        "actions": ["join"],
        "size": RUSH | LARGE,
        "edition": "rush",
        "took": 90.0,
        "careful": 330.0,
    }


@pytest.mark.parametrize(
    ("cue", "seconds"),
    [("elder", 67.5), ("phone", 75), ("child", 85), ("coupons", 105), ("coins", 135)],
)
def test_visible_shopper_changes_service_time(cue, seconds):
    assert wait("cashier", [{"load": "basket", cue: True}]) == seconds


def test_staff_affect_the_whole_lane_and_sleep_is_charged_once():
    queue = [{"load": "basket", "phone": True}, {"load": "half trolley"}]
    assert wait("cashier", queue, trainee=True) == 175 * 1.5
    assert wait("cashier", queue, bagger=True) == 175 * 0.75
    assert wait("cashier", queue, asleep=True) == 295
    assert wait("self", queue) == 175 / 4


def test_cast_has_a_render_for_every_queue():
    from worlds.grocery3d.scene import background

    for key in cast():
        assert background(key).size == (960, 540)


def test_opening_lane_matches_the_approved_scene():
    env = Grocery3D()
    first, _ = env.reset(seed=0)
    lane = env.lanes[env.at]
    assert env.at == 4 and lane["view"] == "08-4"
    assert env.waits()[4] == 135 + 240 + 260 + 100 + 120
    env.step(0)
    again, *_ = env.step(1)
    assert np.array_equal(first, again)
    lane["queue"][0]["coins"] = False
    assert env.waits()[4] == 765
    env.reset(seed=0)
    assert env.waits()[4] == 855


@pytest.mark.parametrize("count", [8, 16])
def test_benchmark_shops_require_looking_beyond_loads(count):
    env = Grocery3D(lanes=count)
    tickets = set()
    for seed in range(6):
        env.reset(seed=seed)
        tickets.add((env.items, env.payment))
        waits = env.waits()
        loads = [
            wait(lane["kind"], [{"load": p["load"]} for p in lane["queue"]])
            if seconds is not None
            else float("inf")
            for lane, seconds in zip(env.lanes, waits)
        ]
        winner = waits.index(min(w for w in waits if w is not None))
        assert loads[winner] > min(loads)
        lanes = env.lanes
        env.reset(seed=seed)
        assert env.lanes == lanes
    assert len(tickets) == 6


def test_archived_shop_uses_its_original_seed_and_grading():
    env = Grocery3D(classic=True)
    env.reset(seed=0)
    assert "view" not in env.lanes[env.at]
    assert replay(0, solve(env), classic=True)[1]["success"]


RUSHES = [(size, seed) for size in ({}, LARGE) for seed in range(12)]


@pytest.mark.parametrize("size,seed", RUSHES)
def test_rush_is_a_close_call_the_careful_shopper_wins(size, seed):
    env = Grocery3D(**RUSH, **size)
    env.reset(seed=seed)
    start, early, late = env.at, env.waits(0), env.waits(env.limit)
    favourite = min((w, i) for i, w in enumerate(early) if w is not None)[1]
    first, second = sorted(w for w in late if w is not None)[:2]
    assert CLOSE * second <= first < second
    assert late[favourite] > first  # someone joined the lane that looked best
    assert all(1 <= when < env.limit for when in env.arrivals.values())
    par, best = env.careful()
    assert late[best] == first
    for action in solve(env):
        *_, done, _, info = env.step(action)
    assert done and info["success"] and info["seconds"] == par
    assert info["walked"] == STEP * (len(solve(env)) - 1)
    again = Grocery3D(**RUSH, **size)
    again.reset(seed=seed)
    assert (again.at, again.arrivals) == (start, env.arrivals)


def test_rush_queues_grow_only_when_you_look_again():
    env = Grocery3D(**RUSH)
    env.reset(seed=3)
    lane, when = env.at, None
    assert lane not in env.arrivals or env.arrivals[lane] > 1
    grown = next(i for i in env.arrivals if abs(i - lane) == 1)
    side = 1 if grown > lane else 0
    before, *_ = env.step(side)
    when = env.arrivals[grown]
    for _ in range(when):
        env.step(1 - side)
        after, *_ = env.step(side)
    assert env.moves > when and not np.array_equal(before, after)
    assert (
        len(env.state()["lanes"][grown]["queue"]) == len(env.lanes[grown]["queue"]) + 1
    )


def test_rush_charges_for_the_walk():
    env = Grocery3D(**RUSH)
    env.reset(seed=0)
    par, best = env.careful()
    side = 1 if best > env.at else 0
    # Pace next to the start until the walk alone is too long, then go to the best lane.
    turn = 1 if env.at == 0 else 0
    paces = 0
    while (
        STEP * (paces + abs(best - env.at)) <= par + SLACK - env.waits(env.limit)[best]
    ):
        env.step(turn)
        env.step(1 - turn)
        paces += 2
    for _ in range(abs(best - env.at)):
        env.step(side)
    *_, info = env.step(2)
    assert (info["reason"], info["success"]) == ("walked too long", False)
    assert info["seconds"] > info["careful"] + SLACK


def test_rush_needs_rendered_shops():
    with pytest.raises(ValueError):
        Grocery3D(rush=True, classic=True)
