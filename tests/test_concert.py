"""Exercise the real Gym interface, reward boundaries and frozen policy replay."""

import numpy as np
import pytest

pytest.importorskip("PIL")
from gymnasium.utils.env_checker import check_env

from worlds.concert import MOVES, Concert, replay
from worlds.concert.train import SHAPE, episode, evaluate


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
    from worlds.concert.server import app as concert
    from worlds.grocery.server import app as grocery
    from worlds.cameraman.server import app as cameraman
    from truckpark.server import app as dockyard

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
