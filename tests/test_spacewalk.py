import asyncio

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

pytest.importorskip("PIL")

from worlds.spacewalk import ACTIONS, OXYGEN, Spacewalk
from worlds.spacewalk.train import state


def control(env, name):
    return env.step(ACTIONS.index(name))


def test_image_features_identify_the_active_target_and_drift():
    with Spacewalk() as env:
        for seed in range(20):
            env.reset(seed=seed)
            for repaired in (True, False):
                env.repaired = repaired
                for x, y in (env.airlock, env.panel, (0, 0), (7, 3)):
                    if (x, y) in env.obstacles:
                        continue
                    env.position = x, y
                    dx = int(np.clip(env.target[0] - x, -2, 2))
                    dy = int(np.clip(env.target[1] - y, -2, 2))
                    for vx in (-2, -1, 0, 1, 2):
                        for vy in (-2, -1, 0, 1, 2):
                            env.velocity = vx, vy
                            assert state(env.render())[:4] == (
                                dx + 2,
                                dy + 2,
                                vx + 2,
                                vy + 2,
                            )


def test_contract_and_visible_drift():
    with gym.make("Whim/Spacewalk-v0") as wrapped:
        env = wrapped.unwrapped
        check_env(env, skip_render_check=True)
        frame, _ = env.reset(seed=42)
        env.obstacles = ()
        original = env.position
        np.testing.assert_array_equal(frame, env.reset(seed=42)[0])
        env.obstacles = ()
        move = "right" if env.panel[0] > env.airlock[0] else "left"
        sign = 1 if move == "right" else -1
        frame, *_ = control(env, move)
        assert state(frame)[2:4] == (sign + 2, 2)
        control(env, "coast")
        assert env.position == (original[0] + 2 * sign, original[1])
        # Second thrust builds speed 2; single retro-brake reduces speed to 1, second stops it.
        control(env, move)
        assert env.velocity == (2 * sign, 0)
        frame, *_ = control(env, "brake")
        assert env.velocity == (sign, 0)
        frame, *_ = control(env, "brake")
        assert state(frame)[2:4] == (2, 2)


def test_obstacles_and_propellant_limit():
    env = Spacewalk()
    env.reset(seed=42)
    assert len(env.obstacles) >= 2
    ox, oy = env.obstacles[0]
    env.position = (ox - 1, oy)
    env.velocity = (0, 0)
    _, reward, done, _, info = control(env, "right")
    assert done and reward == -2.0 and info["reason"] == "hull impact"

    env.reset(seed=42)
    env.obstacles = ()
    env.propellant = 0
    control(env, "right")
    assert env.velocity == (0, 0)


@pytest.mark.parametrize("mode", ["timeout", "reel"])
def test_abort_and_reset(mode):
    env = Spacewalk()
    env.reset(seed=42)
    with pytest.raises(ValueError):
        env.step(19)
    control_name = "latch" if mode == "timeout" else "up"
    for _ in range(OXYGEN):
        _, _, done, truncated, info = control(env, control_name)
        if done:
            break
    assert done and not truncated and info["score"] == 0
    assert info["reason"] == (
        "out of oxygen" if mode == "timeout" else "safety reel tripped"
    )
    if mode == "timeout":
        assert info["oxygen"] == 0 and not info["repaired"]
    with pytest.raises(RuntimeError):
        control(env, "coast")
    _, info = env.reset(seed=42)
    assert info["oxygen"] == OXYGEN and not info["repaired"]


def test_repair_requires_a_stationary_latch_and_safe_return():
    pytest.importorskip("shapely")
    from worlds.headless import collect, replay

    example = collect("spacewalk")
    env = Spacewalk()
    env.reset(seed=example["seed"])
    for i, action in enumerate(example["actions"]):
        moving = env.velocity != (0, 0)
        _, _, _, _, info = env.step(action)
        if ACTIONS[action] == "latch" and moving:
            assert not info["repaired"]
        if info["repaired"]:
            assert (
                ACTIONS[action] == "latch"
                and env.position == env.panel
                and env.velocity == (0, 0)
            )
            break
    assert info["repaired"] and info["score"] == 0
    repaired_only = {
        **example,
        "actions": example["actions"][: i + 1],
        "verdict": {"score": 1},
    }
    assert replay(repaired_only)["score"] == 0
    assert replay(example)["score"] == 1


@pytest.mark.parametrize("remaining,score", [(0, 0), (1, 1)])
def test_replay_requires_oxygen_after_final_latch(remaining, score):
    pytest.importorskip("shapely")
    from worlds.headless import collect, replay

    trace = collect("spacewalk")
    idle_ticks = OXYGEN - len(trace["actions"]) - remaining
    trace["actions"] = [ACTIONS.index("brake")] * idle_ticks + trace["actions"]
    grade = replay(trace)
    assert grade["info"]["repaired"] and grade["info"]["oxygen"] == remaining
    assert grade["score"] == score
    assert grade["reason"] == ("back inside" if score else "out of oxygen")


def test_tool_images_and_terminal_grade_match_gym():
    pytest.importorskip("mcp")
    pytest.importorskip("shapely")
    from truckpark.tool import image_url
    from worlds.headless import collect
    from worlds.spacewalk.mcp import create_server

    async def play():
        trace = collect("spacewalk")
        server = create_server(trace["seed"])
        env = Spacewalk()
        frame, _ = env.reset(seed=trace["seed"])
        reply = await server.call_tool("observe", {})
        assert reply[0].data == image_url(frame).split(",", 1)[1]
        for action in trace["actions"]:
            frame, _, done, _, info = env.step(action)
            reply = await server.call_tool("maneuver", {"control": ACTIONS[action]})
            assert reply[0].data == image_url(frame).split(",", 1)[1]
            if done:
                assert info["score"] == 1 and "1/1" in reply[1].text
            else:
                assert len(reply) == 1

    asyncio.run(play())
