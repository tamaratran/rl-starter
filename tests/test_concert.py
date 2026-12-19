"""Exercise the real Gym interface, reward boundaries and frozen policy replay."""

import asyncio

import numpy as np
import pytest

pytest.importorskip("PIL")
from gymnasium.utils.env_checker import check_env

from worlds.concert import MOVES, Concert, replay
from worlds.concert.train import SHAPE, episode, evaluate


def test_mcp_matches_the_registered_gym_floor():
    pytest.importorskip("mcp")
    import gymnasium as gym
    from mcp.server.fastmcp.exceptions import ToolError

    from truckpark.tool import image_url
    from worlds.concert.mcp import create_server

    async def run():
        server = create_server(200000)
        assert {tool.name for tool in await server.list_tools()} == {"observe", "move"}
        with gym.make("Whim/Concert-v0") as env:
            frame, _ = env.reset(seed=200000)
            observed = await server.call_tool("observe", {})
            assert len(observed) == 1
            assert observed[0].data == image_url(frame).split(",", 1)[1]
            args = {"direction": "down", "pace": "walk"}
            while True:
                frame, _, done, _, info = env.step(MOVES.index(("down", "walk")))
                moved = await server.call_tool("move", args)
                assert moved[0].data == image_url(frame).split(",", 1)[1]
                if done:
                    assert info["reason"] == "out of time"
                    assert info["reason"] in moved[1].text
                    break
                assert len(moved) == 1
            with pytest.raises(ToolError):
                await server.call_tool("move", args)

    asyncio.run(run())


def test_concert_contract_and_contact():
    check_env(Concert(), skip_render_check=True)
    env = Concert()
    env.reset(seed=1)
    x, y = env.player
    target = x, y - 1
    env.crowd.add(target)
    before = env.remaining
    _, reward, done, _, info = env.step(MOVES.index(("up", "walk")))
    assert not done and reward < 0 and info["remaining"] == before - 3
    assert env.player == target and (x, y) in env.crowd
    _, reward, done, _, info = env.step(MOVES.index(("down", "hurry")))
    assert done and reward == -1 and info["reason"] == "knockdown"
    with pytest.raises(RuntimeError):
        env.step(0)


def test_concert_crowd_shifts_deterministically_and_clusters_near_stage():
    env1, env2 = Concert(), Concert()
    env1.reset(seed=42)
    env2.reset(seed=42)
    initial = set(env1.crowd)
    env1.step(MOVES.index(("up", "walk")))
    env2.step(MOVES.index(("up", "walk")))
    assert env1.crowd == env2.crowd
    assert env1.crowd != initial
    front, back = 0, 0
    for seed in range(40):
        env1.reset(seed=seed)
        front += sum(1 for _, r in env1.crowd if r < 4)
        back += sum(1 for _, r in env1.crowd if r >= 6)
    assert front > back


def test_deadline_at_and_after_arrival():
    env = Concert()
    for seconds, reason in [(1, "out of time"), (2, "met friend")]:
        env.reset(seed=7)
        x, y = env.friend
        env.player = x, y + 1
        env.remaining = seconds
        _, reward, done, _, info = env.step(MOVES.index(("up", "walk")))
        assert done and info["reason"] == reason
        assert reward == (1 if seconds == 2 else -1)


def test_training_changes_table_and_evaluation_is_frozen():
    q = np.zeros(SHAPE)
    rng = np.random.default_rng(3)
    episode(q, 7, rng, learn=True, epsilon=1)
    assert np.any(q != 0)
    q.setflags(write=False)
    counts, trace = evaluate(q, 100001, 4, trace_seed=100001)
    assert sum(counts.values()) == 4
    _, verdict = replay(trace["seed"], trace["actions"])
    assert verdict == trace["verdict"]


def test_independent_origins_and_bundled_checkpoint():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from truckpark.server import app as dockyard
    from worlds.cameraman.server import app as cameraman
    from worlds.concert.server import app as concert
    from worlds.grocery.server import app as grocery

    for app, title in [
        (concert, "Concert"),
        (grocery, "Grocery checkout"),
        (cameraman, "Cameraman"),
        (dockyard, "Dockyard"),
    ]:
        client = TestClient(app)
        assert f"<title>{title}" in client.get("/").text
        path = "/style.css" if app is dockyard else "/worlds.css"
        assert client.get(path).headers["content-type"].startswith("text/css")
        assert client.get("/cameraman/").status_code == 404
    client = TestClient(concert)
    actions = client.get("/policy", params={"seed": 200000}).json()["actions"]
    result = client.post("/floor", json={"seed": 200000, "actions": actions}).json()
    assert result["score"] == 1 and result["reason"] == "met friend"
    assert (
        client.post(
            "/floor", json={"seed": 200000, "actions": actions + [1]}
        ).status_code
        == 422
    )
    assert (
        client.post("/floor", json={"seed": 200000, "actions": [8]}).status_code == 422
    )


def test_friend_is_only_told_apart_by_cap_and_jacket_together():
    from worlds.concert.scene import HATS, TOPS

    for seed in range(30):
        env = Concert()
        env.reset(seed=seed)
        cap, jacket = env.brief.replace(" jacket", "").split(" cap and ")
        friend = env.looks[env.friend]
        assert (friend["hat"], friend["top"]) == (cap, TOPS[jacket])
        others = [env.looks[cell] for cell in env.crowd]
        assert not any(o["hat"] == cap and o["top"] == TOPS[jacket] for o in others)
        assert any(o["hat"] == cap for o in others)
        assert any(o["top"] == TOPS[jacket] for o in others)
        assert cap in HATS
        # People keep their clothes as they shuffle.
        before = sorted(map(repr, others))
        env.step(MOVES.index(("left", "walk")))
        if env.reason == "walking":
            assert sorted(repr(env.looks[cell]) for cell in env.crowd) == before
