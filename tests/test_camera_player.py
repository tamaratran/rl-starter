import asyncio
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

pytest.importorskip("PIL")
from worlds.cameraman import Cameraman, replay
from worlds.cameraman.scene import SHOTS, reference_camera


def take(mirrored=False):
    return [
        dict(zip(("pan", "tilt", "zoom"), reference_camera(i, mirrored)))
        for i in range(SHOTS)
    ]


def test_grader_replays_every_shot_and_checks_the_recorded_movement():
    check_env(Cameraman(), skip_render_check=True)
    trace = {"case": "studio", "seed": 42, "actions": take(), "score": 0}
    frame, good = replay(trace)
    assert good["score"] == 1 and good["worst_frame_error"] < 1e-12
    assert replay({**trace, "actions": take()[:-1]})[1]["reason"] == "incomplete"
    # Change only a middle shot. The last image still matches.
    trace["actions"][2]["pan"] += 0.9
    final, bad = replay({**trace, "score": 1})
    assert np.array_equal(frame, final) and bad["score"] == 0
    assert (
        replay({**trace, "case": "reverse-marks", "actions": take()})[1]["score"] == 0
    )
    assert (
        replay({**trace, "case": "reverse-marks", "actions": take(True)})[1]["score"]
        == 1
    )
    env = gym.make("Whim/Cameraman-v0")
    env.reset(seed=42)
    for pose in take():
        env.step(list(pose.values()))
    with pytest.raises(RuntimeError, match="finished"):
        env.step([1, 0, 1])


def test_mcp_can_inspect_full_shot_and_preview_without_recording(tmp_path):
    pytest.importorskip("mcp")
    from worlds.cameraman.mcp import Task, create_server

    task = Task.load(Path(__file__).parents[1] / "evals/cameraman/visual.json")
    output = tmp_path / "attempt.json"
    server = create_server(task, output, "test", "test")

    async def film():
        assert {tool.name for tool in await server.list_tools()} == set(task.tools)
        assert (await server.call_tool("reference", {"shot": 3}))[
            0
        ].mimeType == "image/png"
        first = await server.call_tool("observe", {})
        preview = await server.call_tool("viewfinder", take()[0])
        assert first[0].data != preview[0].data
        assert json.loads(output.read_text())["actions"] == []
        for settings in take():
            result = await server.call_tool("record", settings)
        assert "complete" in result[1].text

    asyncio.run(film())
    assert replay(json.loads(output.read_text()))[1]["score"] == 1


def test_independent_routes_and_recorded_exports():
    pytest.importorskip("imageio_ffmpeg")
    from fastapi.testclient import TestClient

    from worlds.server import app

    client = TestClient(app)
    for url in (
        "/",
        "/dockyard/",
        "/grocery/",
        "/cameraman/",
        "/cameraman/reference.mp4",
    ):
        assert client.get(url).is_success
    for recording in client.get("/grocery/recordings").json().values():
        board = {k: recording[k] for k in ("case", "seed")}
        assert "score" not in client.post("/grocery/board", json=board).json()
        board["choice"] = recording["actions"][0]
        assert client.post("/grocery/board", json=board).json()["score"] == 1
    assert client.post("/cameraman/movie", json={"actions": []}).status_code == 422
    assert (
        client.post("/cameraman/view", json={"actions": take()}).json()["verdict"][
            "score"
        ]
        == 1
    )
    good = client.post("/cameraman/movie", json={"actions": take()})
    assert good.headers["content-type"] == "video/mp4" and good.content[4:8] == b"ftyp"
    different = take()
    different[2]["pan"] += 0.9
    assert (
        client.post("/cameraman/movie", json={"actions": different}).content
        != good.content
    )


def test_moving_camera_is_scored_by_distance_from_the_real_video():
    from worlds.cameraman.moving import (
        KEYS,
        CameramanMoving,
        moments,
        real_camera,
    )
    from worlds.cameraman.scene import CUTS

    def film(paths):
        env = CameramanMoving()
        frame, _ = env.reset(seed=7)
        assert frame.shape == env.observation_space.shape
        for path in paths:
            _, reward, done, _, info = env.step(path)
        assert done and reward == info["score"]
        return info["score"]

    followed = [real_camera(s)[moments(s) - CUTS[s]] for s in range(SHOTS)]
    locked = [
        np.tile(np.median(real_camera(s), axis=0), (KEYS, 1)) for s in range(SHOTS)
    ]
    elsewhere = [np.tile([2.5, 0.0, 0.75], (KEYS, 1))] * SHOTS
    # Following the real camera's push-ins beats holding still on the right dancer.
    assert film(followed) > 0.85 > film(locked) > 0.5 > film(elsewhere) == 0


def test_tracked_camera_moves_and_the_dancer_walks():
    from worlds.cameraman import moving, tracked
    from worlds.cameraman.scene import STAGE

    path, away = tracked.real_path(3)
    assert np.ptp(path[:, 0]) > 0.05 and np.ptp(away) > 0.5 * STAGE
    best = [tracked.closest(shot) for shot in range(SHOTS)]
    trace = {"seed": 0, "case": "studio", "actions": best}
    assert tracked.replay(trace)[1]["score"] > 0.9
    old = [
        moving.real_camera(s)[moving.moments(s) - moving.CUTS[s]] for s in range(SHOTS)
    ]
    assert tracked.replay(trace | {"actions": old})[1]["score"] < 0.8
    env = gym.make("Whim/Cameraman-v2").unwrapped
    frame, _ = env.reset(seed=0)
    assert frame.shape == env.observation_space.shape
