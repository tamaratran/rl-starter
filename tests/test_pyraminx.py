"""Check the physical twists and both image-based interfaces against Gymnasium."""

import asyncio

import gymnasium as gym
import numpy as np
import pytest

pytest.importorskip("PIL")
from gymnasium.utils.env_checker import check_env

from worlds.pyraminx import LIMIT, Pyraminx, replay
from worlds.pyraminx.geometry import HOME, MOVES, TURNS
from worlds.pyraminx.scene import read_stickers, render
from worlds.pyraminx.train import checkpoint, episode


def test_layer_and_tip_permutations():
    ids = np.arange(36)
    for i, move in enumerate(MOVES):
        perm = TURNS[i]
        np.testing.assert_array_equal(np.sort(perm), ids)
        np.testing.assert_array_equal(perm[perm][perm], ids)
        np.testing.assert_array_equal(perm[TURNS[i ^ 1]], ids)
        assert np.count_nonzero(perm != ids) == (12 if move[0].isupper() else 3)
    # Viewed down U, clockwise carries the front tip sticker onto the left face.
    assert TURNS[MOVES.index("U")][18] == TURNS[MOVES.index("u")][18] == 0
    # The adjacent edge travels with the layer and stays in place on a tip twist.
    assert TURNS[MOVES.index("U")][20] == 2 and TURNS[MOVES.index("u")][20] == 20


def test_deeper_scrambles_supported():
    env = Pyraminx()
    frame, info = env.reset(seed=7)
    assert frame.shape == env.observation_space.shape and info["score"] == 0
    _, info_cancel = env.reset(seed=2647)
    assert info_cancel["score"] == 0
    env.reset(seed=7, options={"depth": 8})
    with pytest.raises(ValueError):
        env.reset(seed=7, options={"depth": 9})


def test_gym_contract_deadline_and_pixels():
    check_env(Pyraminx(), skip_render_check=True)
    with gym.make("Whim/Pyraminx-v0") as env:
        frame, _ = env.reset(seed=200000)
        np.testing.assert_array_equal(frame, env.reset(seed=200000)[0])
        for i in range(LIMIT):
            frame, reward, solved, timeout, info = env.step(i % 2)
            np.testing.assert_array_equal(read_stickers(frame), env.unwrapped.stickers)
            assert reward == -0.02 and not solved and timeout == (i + 1 == LIMIT)
        assert info["reason"] == "turn limit"
        with pytest.raises(RuntimeError):
            env.step(0)


def test_trained_actions_solve_the_demo_on_replay():
    actions, info = episode(checkpoint(), 200000, 3, np.random.default_rng(200000))
    assert [MOVES[i] for i in actions] == ["R'", "b", "l'"]
    frame, verdict = replay(200000, 3, actions)
    assert verdict == info == {"score": 1, "turns": 3, "reason": "solved"}
    np.testing.assert_array_equal(frame, render(HOME))


def test_browser_and_mcp_replay_the_same_images():
    pytest.importorskip("fastapi")
    pytest.importorskip("mcp")
    from fastapi.testclient import TestClient

    from worlds.pyraminx.mcp import create_server
    from worlds.pyraminx.server import app

    async def play():
        server = create_server(200000, 3)
        frame = await server.call_tool("observe", {})
        with TestClient(app) as client:
            assert "Pyraminx" in client.get("/").text
            moves = client.get("/policy", params={"seed": 200000}).json()["moves"]
            for i in range(len(moves) + 1):
                state = client.post(
                    "/board", json={"seed": 200000, "moves": moves[:i]}
                ).json()
                assert frame[0].data == state["image"].split(",", 1)[1]
                assert state["solid"].startswith("data:image/png;base64,")
                if i < len(moves):
                    frame = await server.call_tool("turn", {"move": moves[i]})
            assert "solved" in frame[1].text and state["score"] == 1
            assert (
                client.post(
                    "/board", json={"seed": 200000, "moves": moves + ["L"]}
                ).status_code
                == 422
            )

    asyncio.run(play())
