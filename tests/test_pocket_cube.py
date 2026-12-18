"""Check physical turns, exact verification, truncation and seeded policy replay."""

import asyncio

import gymnasium as gym
import numpy as np
import pytest

pytest.importorskip("PIL")
from gymnasium.utils.env_checker import check_env

from worlds.pocket_cube import LIMIT, PocketCube, replay
from worlds.pocket_cube.geometry import HOME, TURNS
from worlds.pocket_cube.scene import observation_key, render
from worlds.pocket_cube.train import checkpoint, episode


def test_quarter_turns_move_the_marked_corner_and_undo_exactly():
    # The marked UFR sticker goes to UFL on U, UBR on R, and DFR on F.
    ids = np.arange(24)
    for cw, dest in [(0, 2), (2, 16), (4, 14)]:
        turned = ids[TURNS[cw]]
        assert turned[dest] == 3
        assert np.count_nonzero(turned != ids) == 12
        assert np.array_equal(turned[TURNS[cw + 1]], ids)
        for _ in range(3):
            turned = turned[TURNS[cw]]
        assert np.array_equal(turned, ids)


def test_deeper_scrambles_supported():
    env = PocketCube()
    frame, info = env.reset(seed=7)
    assert frame.shape == env.observation_space.shape and info["score"] == 0
    env.reset(seed=7, options={"depth": 8})
    with pytest.raises(ValueError):
        env.reset(seed=7, options={"depth": 9})


def test_gym_seed_deadline_and_image_key():
    check_env(PocketCube(), skip_render_check=True)
    env = gym.make("Whim/PocketCube-v0")
    frame, _ = env.reset(seed=8, options={"depth": 3})
    np.testing.assert_array_equal(frame, env.reset(seed=8, options={"depth": 3})[0])
    assert len(set(bytes.fromhex(observation_key(render(HOME))))) == 7
    for i in range(LIMIT):
        _, _, solved, timeout, info = env.step(i % 2)
        assert not solved and timeout == (i + 1 == LIMIT)
    assert info["reason"] == "turn limit"
    with pytest.raises(RuntimeError):
        env.step(0)


def test_bundled_policy_solves_each_depth_and_replays():
    for depth in (1, 2, 3):
        actions, info = episode(
            checkpoint(), 200000, depth, np.random.default_rng(200000)
        )
        image, verdict = replay(200000, depth, actions)
        assert verdict == info and info["score"] == 1
        np.testing.assert_array_equal(image, render(HOME))
        with pytest.raises(RuntimeError):
            replay(200000, depth, [*actions, 0])


def test_standalone_cube_and_mcp_agree():
    pytest.importorskip("fastapi")
    pytest.importorskip("mcp")
    from fastapi.testclient import TestClient

    from worlds.pocket_cube.mcp import create_server
    from worlds.pocket_cube.server import app

    async def run():
        client = TestClient(app)
        assert "Pocket Cube" in client.get("/").text
        assert client.get("/cube.css").status_code == 200
        moves = client.get("/policy", params={"seed": 200000, "depth": 3}).json()[
            "moves"
        ]
        assert moves == ["R'", "F", "R"]
        server = create_server(200000, 3)
        frame = await server.call_tool("observe", {})
        for i in range(len(moves) + 1):
            state = client.post(
                "/board", json={"seed": 200000, "moves": moves[:i]}
            ).json()
            assert frame[0].data == state["image"].split(",", 1)[1]
            if i < len(moves):
                frame = await server.call_tool("turn", {"move": moves[i]})
        assert "solved" in frame[1].text and state["score"] == 1
        assert (
            client.post("/board", json={"seed": 0, "moves": ["X"]}).status_code == 422
        )

    asyncio.run(run())
