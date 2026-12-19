import json

import gymnasium as gym
import numpy as np
import pytest
import worlds  # Registers the namespaced repository environments.
from fastapi.testclient import TestClient
from gymnasium.utils.env_checker import check_env

from truckpark.env import DockyardEnv
from truckpark.grade import grade
from truckpark.physics import CASES, CENTER, REAR, TARGET, Pose
from truckpark.server import WEB, app
from truckpark.verifier import Verifier


def test_gym_and_image():
    env = gym.make("Whim/Dockyard-v0", render_mode="rgb_array").unwrapped
    check_env(env)
    first, _ = env.reset(seed=42)
    again, _ = env.reset(seed=42)
    np.testing.assert_array_equal(first, again)
    next_frame, *_ = env.step([0, -2, 2])
    assert next_frame.dtype == np.uint8 and next_frame.shape[2] == 3
    assert np.any(next_frame != first)


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("seed", [0, 7, 42, 931])
def test_starts_solvable(case, seed):
    env = DockyardEnv()
    env.reset(seed=seed, options={"case": case})
    for action in env.reference:
        _, reward, done, truncated, info = env.step(action)
        if done or truncated:
            break
    assert (reward, done, truncated, info["reason"]) == (1, True, False, "parked")


@pytest.mark.parametrize(
    "case,action,reason",
    [
        ("straight", [32, -2, 2], "contact: north doorpost"),
        ("straight", [0, -2, 2], "contact: back wall"),
        ("angle", [0, -2, 2], "jackknife"),
        ("straight", [0, 0, 2], "time limit"),
    ],
)
def test_failures(case, action, reason):
    env = DockyardEnv()
    env.reset(seed=42, options={"case": case})
    while not env.done:
        previous = env.elapsed
        _, reward, t, tr, info = env.step(action)
    assert reward == 0 and info["reason"] == reason
    assert tr == (reason == "time limit") and t != tr
    if reason == "contact: north doorpost":
        assert env.elapsed - previous < action[2]  # Contact inside the command.
    with pytest.raises(RuntimeError):
        env.step(action)


def test_park_requires_entry_alignment_and_hold():
    from math import pi

    vf = Verifier()
    p = Pose(TARGET + REAR, CENTER, pi, pi)
    vf.update(p, p, 0.0, 2.0)
    assert vf.reason == "driving"
    vf.crossed_in_reverse = True
    vf.update(p, p, -1.0, 1.0)
    vf.update(p, p, 0.0, 0.7)
    assert vf.reason == "driving"
    vf.update(p, p, 0.0, 0.3)
    assert vf.reason == "parked"


def test_model_traces_and_independent_grading():
    web = WEB
    success = json.loads((web / "agent-run.json").read_text())
    failure = json.loads((web / "agent-angle.json").read_text())
    assert grade(success)["score"] == 1
    failure["score"] = 1
    assert grade(failure)["score"] == 0
    assert grade({**success, "actions": []})["score"] == 0


def test_drive_endpoint_returns_frame_and_handles_retries():
    client = TestClient(app)
    a = client.post("/api/episodes", json={"case": "straight", "seed": 42}).json()
    b = client.post("/api/episodes", json={"case": "straight", "seed": 42}).json()
    assert a["id"] != b["id"] and a["image"] == b["image"]
    url = "/api/episodes/" + a["id"] + "/drive"
    cmd = {"revision": 0, "steer_deg": 0, "speed_mps": -1, "seconds": 1}
    first = client.post(url, json=cmd).json()
    assert first["calls"] == 1 and first["image"].startswith("data:image/png;base64,")
    assert first["image"] != a["image"]
    assert first == client.post(url, json=cmd).json()
    assert client.post(url, json={**cmd, "seconds": 2}).status_code == 409
    assert client.post(url, json={**cmd, "seconds": 40}).status_code == 422
    assert client.post(url.replace(a["id"], b["id"]), json=cmd).json() == first


def test_refresh_preserves_crash_and_reset_starts_a_fresh_run():
    client = TestClient(app)
    start = {"case": "straight", "seed": 42}
    episode = client.post("/api/episodes", json=start).json()
    url = "/api/episodes/" + episode["id"]
    initial = client.get(url).json()
    assert (initial["image"], initial["history"]) == (episode["image"], [])
    assert (initial["case"], initial["seed"]) == ("straight", 42)
    action = {"steer_deg": 32, "speed_mps": -2, "seconds": 2}
    state = initial
    while state["reason"] == "driving":
        command = {**action, "revision": state["calls"]}
        state = client.post(url + "/drive", json=command).json()
    assert state["reason"] == "contact: north doorpost"
    assert client.post(url + "/drive", json=command).json() == state
    assert (
        client.post(
            url + "/drive", json={**action, "revision": state["calls"]}
        ).status_code
        == 409
    )
    response = client.get(url)
    assert response.headers["cache-control"] == "no-store"
    restored = response.json()
    assert {k: restored[k] for k in state} == state
    assert [row["calls"] for row in restored["history"]] == list(
        range(1, state["calls"] + 1)
    )
    assert restored["history"][-1] == {
        "action": action,
        "reason": state["reason"],
        "calls": state["calls"],
    }
    fresh = client.post("/api/episodes", json=start).json()
    assert fresh["id"] != episode["id"]
    assert fresh["image"] == initial["image"]
    assert fresh["reason"] == "driving" and fresh["calls"] == 0
    assert client.get("/api/episodes/missing").status_code == 404
