"""Spacewalk3D: repair a panel and get back to the airlock, graded by the simulator."""

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.spacewalk3d import (
    BODY,
    GENTLE,
    MOVES,
    OXYGEN,
    PULSE,
    TETHER,
    Spacewalk3D,
    replay,
    solve,
)
from worlds.spacewalk3d.film import FPS, film, pictures
from worlds.spacewalk3d.scene import AIRLOCK, BOXES, HEIGHT, SITES, WIDTH, axes, hidden


def walk(seed=0, still=True):
    env = Spacewalk3D()
    env.reset(seed=seed)
    if still:
        env.speed = np.zeros(3)
    return env


def go(env, *names):
    for name in names:
        out = env.step(MOVES.index(name))
    return out


def test_same_seed_same_walk_and_seeds_differ():
    a, b = walk(3, False), walk(3, False)
    assert a.site == b.site and (a.speed == b.speed).all() and a.turn == b.turn
    assert np.array_equal(a.render(), b.render())
    assert len({walk(seed).site for seed in range(40)}) == len(SITES)


def test_every_panel_and_the_airlock_sit_on_the_skin_with_room_to_reach():
    for point, out in (AIRLOCK, *SITES):
        point, out = np.array(point), np.array(out)
        on = [np.allclose(point, np.clip(point, low, high)) for low, high, _ in BOXES]
        assert any(on)
        stand = point + (BODY + 0.5) * out
        for low, high, _ in BOXES:
            assert np.hypot.reduce(stand - np.clip(stand, low, high)) >= BODY


@pytest.mark.parametrize("seed", range(6))
def test_reference_astronaut_gets_back_inside(seed):
    env = walk(seed, False)
    actions = solve(env)
    assert len(actions) < OXYGEN
    _, info = replay(seed, actions)
    assert info == {
        "reason": "back inside",
        "oxygen": info["oxygen"],
        "repaired": True,
        "success": True,
    }
    assert replay(seed, [MOVES[a] for a in actions])[1] == info


def test_the_start_drifts_until_it_is_stopped():
    env = walk(0, False)
    assert 0.04 <= np.hypot.reduce(env.speed) <= 0.12
    before = env.at.copy()
    go(env, "coast", "coast")
    assert np.allclose(env.at - before, env.speed * 4)


def test_thrust_adds_speed_the_way_you_face_and_nothing_slows_you():
    env = walk()
    ahead, right, up = axes(env.yaw, env.pitch)
    go(env, "thrust forward")
    assert np.allclose(env.speed, PULSE * ahead)
    go(env, "coast", "coast", "coast")
    assert np.allclose(env.speed, PULSE * ahead)
    go(env, "thrust back", "thrust right", "thrust up")
    assert np.allclose(env.speed, PULSE * (right + up))
    go(env, "thrust left", "thrust down")
    assert np.allclose(env.speed, 0)
    go(env, "turn left", "turn left", "turn left", "thrust forward")
    assert np.allclose(env.speed, PULSE * -right, atol=1e-9)


def test_looking_changes_the_view_not_the_motion():
    env = walk()
    first = env.render()
    at = env.at.copy()
    frame = go(env, "look down", "look down", "turn left")[0]
    assert (env.at == at).all() and not np.array_equal(frame, first)
    for _ in range(12):
        go(env, "look up")
    assert env.nod == 5
    go(env, "thrust forward")
    assert env.speed[2] > 0.9 * PULSE


def test_a_slow_touch_bumps_and_a_fast_one_ends_the_walk():
    env = walk()
    env.at = np.array((3.0, 0.0, 2.0))
    env.speed = np.array((0.0, 0.0, -0.4))
    for _ in range(4):
        _, _, done, _, info = go(env, "coast")
    assert not done and env.at[2] >= 0.6 + BODY - 1e-9 and env.speed[2] == 0
    env.speed = np.array((0.0, 0.0, -0.3))
    env.at = np.array((3.0, 0.0, 6.0))
    go(env, "thrust down", "thrust down")
    for _ in range(10):
        _, reward, done, _, info = go(env, "coast")
        if done:
            break
    assert (reward, info["reason"], info["success"]) == (0.0, "hit the station", False)
    with pytest.raises(RuntimeError):
        env.step(0)


def test_the_tether_stops_you_at_its_length():
    env = walk()
    env.speed = np.array((0.0, 0.8, 0.0))
    for _ in range(30):
        go(env, "coast")
    assert np.hypot.reduce(env.at - np.array(AIRLOCK[0])) <= TETHER + 1e-9
    assert abs(env.speed[1]) < 1e-9


def test_repair_needs_the_right_panel_close_and_slow():
    env = walk()
    env.site = 2
    point, out = (np.array(v) for v in SITES[2])
    other = np.array(SITES[1][0]) + np.array(SITES[1][1])
    for at, speed, works in (
        (other, 0.0, False),
        (point + 4 * out, 0.0, False),
        (point + out, GENTLE + 0.05, False),
        (point + out, 0.1, True),
    ):
        env.at, env.speed, env.repaired = at.copy(), speed * out, False
        assert go(env, "repair")[4]["repaired"] is works


def test_latch_only_after_the_repair_and_only_at_the_airlock():
    env = walk()
    go(env, "latch")
    assert env.reason == "on the walk"
    env.repaired = True
    env.at = np.array(SITES[3][0]) + np.array(SITES[3][1])
    go(env, "latch")
    assert env.reason == "on the walk"
    env.at = np.array(AIRLOCK[0]) + np.array(AIRLOCK[1])
    _, reward, done, _, info = go(env, "latch")
    assert (reward, done, info["reason"], info["success"]) == (
        1.0,
        True,
        "back inside",
        True,
    )


def test_oxygen_runs_out():
    env = walk()
    for k in range(OXYGEN):
        _, reward, done, truncated, info = go(env, "turn left")
        assert done is (k == OXYGEN - 1)
    assert (reward, truncated, info["reason"]) == (0.0, False, "ran out of oxygen")
    assert info["oxygen"] == 0


def test_gym_make_and_bad_actions():
    env = gym.make("Whim/Spacewalk3D-v0")
    frame, info = env.reset(seed=0)
    assert frame.shape == (HEIGHT, WIDTH, 3) and frame.dtype == np.uint8
    assert env.observation_space.contains(frame)
    assert info["oxygen"] == OXYGEN and not info["repaired"]
    with pytest.raises(ValueError):
        env.unwrapped.step(len(MOVES))
    with pytest.raises(RuntimeError):
        Spacewalk3D().step(0)


def test_the_picture_shows_the_fault_until_it_is_repaired():
    env = walk()
    point, out = (np.array(v) for v in SITES[env.site])
    env.at = point + 2.0 * out + np.array((0.0, -3.0, 0.0))
    env.turn, env.nod = 0, -2
    assert amber(env.render()) > 200
    env.repaired = True
    assert amber(env.render()) == 0


def test_model_sees_only_the_picture_its_moves_and_its_notes(monkeypatch):
    env = walk(1, False)
    plan = [MOVES[a] for a in solve(env)]
    script = iter(
        [plan[k : k + extra.WALK_BURST] for k in range(0, len(plan), extra.WALK_BURST)]
    )
    prompts = []

    def ask(model, prompt, image, schema, cache, **_):
        prompts.append(prompt)
        assert image.size == (WIDTH, HEIGHT)
        assert schema["properties"]["moves"]["items"]["enum"] == list(MOVES)
        return {
            "proposal": {"notes": "n", "moves": next(script)},
            "request_hash": "h",
            "input_tokens": 1,
            "output_tokens": 1,
            "cost": 0.0,
            "seconds": 0.0,
        }

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, more = extra.spacewalk3d("m", None, 1)
    assert (score, reason) == (1.0, "back inside")
    assert more["actions"] == plan
    assert replay(1, more["actions"])[1]["success"]
    for banned in ("site", str(SITES[env.site][0]), '"at"', "yaw"):
        assert not any(banned in p for p in prompts)

    script = iter([["coast"] * 20, ["fly home"]])
    score, reason, _, more = extra.spacewalk3d("m", None, 1)
    assert (score, reason) == (0.0, "sent no move")
    assert more["actions"] == ["coast"] * extra.WALK_BURST

    script = iter([["turn left"]] * 100)
    score, reason, _, more = extra.spacewalk3d("m", None, 1)
    assert (score, reason) == (0.0, "ran out of calls")
    assert len(more["actions"]) == extra.WALK_CALLS

    script = iter([["coast"] * 8] * 100)
    score, reason, _, more = extra.spacewalk3d("m", None, 1)
    assert score == 0.0 and reason in ("ran out of oxygen", "hit the station")


def test_film_plays_the_same_walk_and_refuses_a_wrong_score(tmp_path):
    actions = [MOVES[a] for a in solve(walk(0, False))]
    row = {"seed": 0, "actions": actions, "score": 1.0, "reason": "back inside"}
    assert sum(1 for _ in pictures(row, "m")) == len(actions) + 3 * FPS
    assert film(row, "m", tmp_path / "a.mp4").stat().st_size > 1000
    with pytest.raises(ValueError):
        film(row | {"score": 0.0}, "m", tmp_path / "b.mp4")
    assert not (tmp_path / "b.mp4").exists()
    none = {"seed": 0, "actions": [], "score": 0.0, "reason": "sent no move"}
    assert film(none, "m", tmp_path / "c.mp4").exists()


def test_no_repair_or_latch_through_the_station():
    env = walk()
    env.site = 2
    env.at = np.array(SITES[2][0]) + np.array((0.0, 0.0, -1.8))
    assert go(env, "repair")[4]["repaired"] is False
    env.repaired = True
    env.at = np.array((0.0, 6.4, 2.1))
    go(env, "latch")
    assert env.reason == "on the walk"
    env.at = np.array((0.0, 7.6, 1.6))
    go(env, "latch")
    assert env.reason == "back inside"


def test_a_fast_glancing_touch_ends_the_walk():
    env = walk()
    env.at = np.array((3.0, 0.0, 0.6 + BODY + 0.05))
    env.speed = np.array((0.7, 0.0, -0.1))
    assert go(env, "coast")[4]["reason"] == "hit the station"
    env = walk()
    env.at = np.array((3.0, 0.0, 0.6 + BODY + 0.05))
    env.speed = np.array((0.5, 0.0, -0.1))
    assert go(env, "coast")[4]["reason"] == "on the walk"


def amber(frame):
    red, green, blue = (frame[..., k].astype(int) for k in range(3))
    return int(((red > 240) & (abs(green - 176) < 8) & (blue < 20)).sum())


def test_a_panel_seen_at_a_slant_is_not_painted_over_and_a_hidden_one_is_not_drawn():
    env = walk()
    env.site = 3
    point = np.array(SITES[3][0])
    env.at = point + np.array((-5.0, 0.0, 1.0))
    env.turn, env.nod = -3, -1
    assert not hidden(env.at, point + 0.1 * np.array(SITES[3][1]))
    assert amber(env.render()) > 20
    env.at = point + np.array((0.0, 0.0, -4.0))
    env.nod = 5
    assert hidden(env.at, point + 0.1 * np.array(SITES[3][1]))
    assert amber(env.render()) == 0


def test_the_large_station_has_sixteen_reachable_panels_on_its_skin():
    from worlds.spacewalk3d import LARGE
    from worlds.spacewalk3d.scene import LARGE_BOXES, LARGE_SITES

    assert len(LARGE_SITES) == 16 == len({site[0] for site in LARGE_SITES})
    assert LARGE_SITES[:8] == SITES
    anchor = np.array(AIRLOCK[0])
    for point, out in LARGE_SITES:
        point, out = np.array(point), np.array(out)
        assert np.hypot.reduce(point + 2 * out - anchor) < LARGE["tether"]
        assert not hidden(point + 2 * out, point + 0.1 * out, LARGE_BOXES)
        assert hidden(point + 2 * out, point - 0.1 * out, LARGE_BOXES)


@pytest.mark.parametrize("seed", range(4))
def test_the_large_walk_needs_every_fault_repaired_before_the_latch(seed):
    from worlds.spacewalk3d import LARGE

    env = Spacewalk3D(**LARGE)
    frame, info = env.reset(seed=seed)
    assert frame.shape == (HEIGHT, WIDTH, 3) and info["oxygen"] == 500
    assert len(env.broken) == 3 == len(set(env.broken))
    assert not env.near(AIRLOCK) or not env.repaired
    actions = solve(env)
    assert len(actions) < 500
    repairs = [k for k, a in enumerate(actions) if MOVES[a] == "repair"]
    assert len(repairs) == 3
    # Stopping one repair short leaves a fault, and the walk is not a success.
    _, short = replay(seed, actions[: repairs[-1]], **LARGE)
    assert not short["repaired"] and not short["success"]
    _, done = replay(seed, actions, **LARGE)
    assert done["success"] and done["reason"] == "back inside"


def test_the_large_benchmark_walk_tells_the_model_how_many_faults(monkeypatch):
    from worlds.spacewalk3d import LARGE

    prompts = []

    def ask(model, prompt, image, schema, cache):
        prompts.append(prompt)
        return {
            "proposal": {"notes": "", "moves": ["coast"]},
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0.0,
            "seconds": 0.0,
            "request_hash": "x",
        }

    monkeypatch.setattr(extra, "ask", ask)
    monkeypatch.setattr(extra, "WALK_CALLS_LARGE", 2)
    score, reason, _, saved = extra.spacewalk3d("m", None, 0, large=True)
    assert score == 0 and reason == "ran out of calls"
    assert saved == {"actions": ["coast", "coast"], "size": LARGE}
    assert "3 panels somewhere" in prompts[0] and "out of 500" in prompts[0]
    assert "every amber panel" in prompts[0] and "of at most 2" in prompts[0]
    row = {"seed": 0, "score": 0.0, "reason": reason} | saved
    assert len(list(pictures(row, "m"))) > 2


def test_a_new_walk_can_start_after_a_repaired_one():
    env = Spacewalk3D()
    env.reset(seed=0)
    for action in solve(env):
        env.step(action)
    assert env.repaired
    _, info = env.reset(seed=1)
    assert not info["repaired"] and env.broken == [env.site]
