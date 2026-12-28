"""Unit tests for the 3D driver's-seat + side-mirror Dockyard environment."""

import gymnasium as gym
import numpy as np
import pytest
from fastapi.testclient import TestClient
from gymnasium.utils.env_checker import check_env

import worlds  # noqa: F401
from truckpark.env import DockyardEnv
from truckpark.physics import CASES
from worlds.dockyard3d import Dockyard3DEnv
from worlds.dockyard3d.render import HEIGHT, LEFT_MIRROR, RIGHT_MIRROR, WIDTH
from worlds.dockyard3d.server import app


def _crop(frame, rect):
    x0, y0, w, h = rect
    return frame[y0 : y0 + h, x0 : x0 + w]


def test_gym_contract_and_determinism():
    env = gym.make("Whim/Dockyard3D-v0", render_mode="rgb_array").unwrapped
    check_env(env)
    first, info1 = env.reset(seed=42, options={"case": "angle"})
    again, info2 = env.reset(seed=42, options={"case": "angle"})
    assert first.shape == (HEIGHT, WIDTH, 3) and first.dtype == np.uint8
    np.testing.assert_array_equal(first, again)
    assert info1 == info2
    nxt, *_ = env.step([16, -1.7, 2])
    assert nxt.shape == (HEIGHT, WIDTH, 3)
    assert np.any(nxt != first)


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("seed", [0, 7, 42])
def test_matches_dockyard_physics_and_solves_reference(case, seed):
    env3d = Dockyard3DEnv()
    env2d = DockyardEnv()
    env3d.reset(seed=seed, options={"case": case})
    env2d.reset(seed=seed, options={"case": case})
    assert env3d.pose == env2d.pose
    for action in env3d.reference:
        _, r3, t3, tr3, info3 = env3d.step(action)
        _, r2, t2, tr2, info2 = env2d.step(action)
        assert env3d.pose == env2d.pose
        assert (r3, t3, tr3, info3) == (r2, t2, tr2, info2)
        if t3 or tr3:
            break
    assert (r3, t3, tr3, info3["reason"]) == (1.0, True, False, "parked")


def test_mirrors_reflect_trailer_articulation_and_backing():
    env = Dockyard3DEnv()
    start_frame, _ = env.reset(seed=42, options={"case": "straight"})
    left_start = _crop(start_frame, LEFT_MIRROR)
    right_start = _crop(start_frame, RIGHT_MIRROR)
    # On a straight approach, the left and right mirrors should be nearly symmetric horizontally.
    diff_straight = np.abs(
        left_start.astype(np.int16) - right_start[:, ::-1].astype(np.int16)
    ).mean()
    assert diff_straight < 15.0

    # Steer left while reversing to articulate the trailer asynchronously.
    turned_frame, *_ = env.step([28, -2.0, 2.0])
    left_turned = _crop(turned_frame, LEFT_MIRROR)
    right_turned = _crop(turned_frame, RIGHT_MIRROR)
    assert np.any(left_turned != left_start)
    assert np.any(right_turned != right_start)
    # Articulation breaks left/right mirror symmetry.
    diff_turned = np.abs(
        left_turned.astype(np.int16) - right_turned[:, ::-1].astype(np.int16)
    ).mean()
    assert diff_turned > diff_straight + 5.0


@pytest.mark.parametrize(
    "case,action,reason",
    [
        ("straight", [32, -2, 2], "contact: north doorpost"),
        ("straight", [0, -2, 2], "contact: back wall"),
        ("angle", [0, -2, 2], "jackknife"),
        ("straight", [0, 0, 2], "time limit"),
    ],
)
def test_failure_verdicts(case, action, reason):
    env = Dockyard3DEnv()
    env.reset(seed=42, options={"case": case})
    while not env.done:
        _, reward, terminated, truncated, info = env.step(action)
    assert reward == 0.0 and info["reason"] == reason
    assert truncated == (reason == "time limit") and terminated != truncated


def test_replay_keeps_one_clock_across_commands():
    from worlds.dockyard3d import film

    # The first command ends between frames. Rounding each command up would
    # add an extra frame, even though the full drive lasts exactly one second.
    row = {
        "seed": 0,
        "case": "straight",
        "actions": [[0, -1, 0.21], [0, -1, 0.29], [0, 0, 0.5]],
        "score": 0,
        "reason": "stopped before parking",
    }
    frames = iter(film.frames(row, "Driver"))
    for _ in range(film.FPS):
        next(frames)
    verdict = list(frames)
    assert len(verdict) == film.FPS
    assert all(frame == verdict[0] for frame in verdict)


def test_server_endpoints_and_trace():
    client = TestClient(app)
    page = client.get("/")
    assert page.status_code == 200 and "Dockyard 3D" in page.text

    ep = client.post("/api/episodes", json={"case": "angle", "seed": 42}).json()
    assert ep["image"].startswith("data:image/png;base64,")
    assert set(ep["pose"]) >= {"x", "y", "cab", "trailer", "steer", "speed", "elapsed"}

    url = f"/api/episodes/{ep['id']}/drive"
    cmd = {"revision": 0, "steer_deg": 16, "speed_mps": -1.7, "seconds": 2}
    res = client.post(url, json=cmd).json()
    assert res["calls"] == 1
    assert len(res["trace"]) > 10
    assert res["image"] != ep["image"]
    # Idempotent retry returns the exact same payload; wrong revision returns 409.
    assert client.post(url, json=cmd).json() == res
    assert client.post(url, json={**cmd, "seconds": 1}).status_code == 409
    assert client.post(url, json={**cmd, "seconds": 40}).status_code == 422

    # Replay catalog provides a solvable reference maneuver.
    rep = client.get("/api/replays/angle/42").json()
    assert len(rep["reference"]["actions"]) > 0
    assert client.get("/api/episodes/missing").status_code == 404


def test_explicit_controls_and_overlay():
    env = Dockyard3DEnv()
    first, _ = env.reset(seed=42, options={"case": "angle"})
    obs, _, _, _, info = env.step(
        {"gear": "R", "steer_deg": 14, "gas": 0.75, "brake": 0.0, "seconds": 1.5}
    )
    assert info["calls"] == 1
    assert env.gear == "R" and env.gas == 0.75 and env.brake == 0.0
    assert obs.shape == (HEIGHT, WIDTH, 3) and np.any(obs != first)
    # Bottom-left steer button turns bright blue; bottom-right gas button turns bright green.
    left_btn = obs[295:340, 20:115]
    gas_btn = obs[295:340, 552:620]
    assert left_btn[:, :, 2].mean() > left_btn[:, :, 0].mean() + 80
    assert gas_btn[:, :, 1].mean() > gas_btn[:, :, 0].mean() + 60

    # Braking turns the brake button bright red.
    obs_brake, *_ = env.step(
        {"gear": "R", "steer_deg": 0, "gas": 0.0, "brake": 1.0, "seconds": 1.0}
    )
    brake_btn = obs_brake[295:340, 460:528]
    assert brake_btn[:, :, 0].mean() > brake_btn[:, :, 2].mean() + 80


def test_player_serves_shared_scene_and_textures():
    client = TestClient(app)
    scene = client.get("/api/scene").json()
    assert [camera["mirror"] for camera in scene["cameras"]] == [False] + [True] * 4
    textures = {surface["texture"] for surface in scene["surfaces"]}
    assert {"ground", "bay", "trailer", "side", "sky"} <= textures
    for texture in textures | {"cab", "rim"}:
        response = client.get(f"/{texture}.webp")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/webp"


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("seed", range(3))
def test_busy_yard_starts_further_out_and_the_reference_still_parks(case, seed):
    from worlds.dockyard3d import LARGE

    plain = Dockyard3DEnv()
    plain.reset(seed=seed, options={"case": case})
    busy = Dockyard3DEnv(**LARGE)
    frame, info = busy.reset(seed=seed, options={"case": case})
    assert frame.shape == (HEIGHT, WIDTH, 3) and info["reason"] == "driving"
    assert len(busy.reference) == len(plain.reference) + 5
    assert 19 < plain.pose.x - busy.pose.x < 21
    for action in busy.reference:
        *_, info = busy.step(action)
    assert info["success"] and info["elapsed"] < 60


def test_busy_yard_has_eight_trailers_and_names_the_one_you_touch():
    from truckpark.physics import BUSY_WALLS, BUSY_YARD, WALLS, YARD
    from worlds.dockyard3d import LARGE
    from worlds.dockyard3d.scene import BUSY, SURFACES

    parked = [name for name in BUSY_WALLS if name.startswith("parked trailer")]
    assert len(parked) == 8 and BUSY_WALLS.items() >= WALLS.items()
    assert BUSY_YARD.covers(YARD) and BUSY_YARD.bounds[0] == -30
    doors = [s for s in BUSY if s.texture == "doors"]
    assert len(doors) == 8 and sum(s.texture == "doors" for s in SURFACES) == 1
    assert sum(s.texture == "paving" for s in BUSY) == 3
    with pytest.raises(ValueError):
        Dockyard3DEnv(yard="huge")
    env = Dockyard3DEnv(**LARGE)
    env.reset(seed=0, options={"case": "straight"})
    plain = Dockyard3DEnv()
    plain.reset(seed=0, options={"case": "straight"})
    assert not np.array_equal(env.render(), plain.render())
    reason = "driving"
    for turn in range(20):  # drift off the lane, into the trailer beside it
        *_, done, late, info = env.step([4 if turn < 2 else 0, -2, 2])
        reason = info["reason"]
        if done or late:
            break
    assert reason == "contact: parked trailer 3"


def test_busy_bench_drive_saves_its_size(monkeypatch):
    from worlds.bench import extra
    from worlds.dockyard3d import LARGE

    def ask(model, prompt, image, schema, cache, budget=None):
        assert "eight parked trailers" in prompt and "of at most 48" in prompt
        return {
            "proposal": {},
            "request_hash": "h",
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0.0,
            "seconds": 0.0,
        }

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, saved = extra.dockyard3d("m", None, "angle", 0, large=True)
    assert (score, reason) == (0.0, "sent no command")
    assert saved == {"case": "angle", "actions": [], "size": LARGE}
    names = [job[1] for job in extra.jobs(None) if job[0] == "dockyard3d"]
    assert len(names) == 18 and names.count("angle, busy yard") == 3


def test_parked_trailers_are_drawn_over_the_warehouse_from_the_yard():
    from worlds.dockyard3d.render import _from_yard
    from worlds.dockyard3d.scene import BUSY, SURFACES

    for surfaces in (SURFACES, BUSY):
        drawn = [surfaces[i] for i in _from_yard(surfaces)]
        assert sorted(map(id, drawn)) == sorted(map(id, surfaces))
        parked = [
            n
            for n, s in enumerate(drawn)
            if s.frame == "yard" and s.texture in ("side", "doors", "front")
        ]
        building = [
            n for n, s in enumerate(drawn) if s.texture in ("warehouse", "post", "bay")
        ]
        truck = [n for n, s in enumerate(drawn) if s.frame in ("trailer", "cab")]
        assert max(building) < min(parked) and max(parked) < min(truck)
