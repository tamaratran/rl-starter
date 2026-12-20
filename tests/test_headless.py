"""Only a fresh simulator can award a headless run its score."""

import json
import subprocess
import sys

import pytest

pytest.importorskip("PIL")
pytest.importorskip("shapely")

from worlds.grocery import GroceryCheckout
from worlds.grocery.policy import grocery_policy
from worlds.headless import SCENARIOS, collect, replay


@pytest.mark.parametrize("name", SCENARIOS)
def test_policy_actions_replay_to_a_win(name):
    trace = json.loads(json.dumps(collect(name)))
    assert replay(trace)["score"] == 1
    trace["actions"].pop()
    trace["verdict"] = {"score": 1}
    grade = replay(trace)
    assert grade["score"] == 0 and grade["reason"] == "incomplete"


@pytest.mark.parametrize("case", ["cash-cart", "card-basket"])
def test_sign_reader_with_shuffled_lanes(case):
    with GroceryCheckout() as env:
        for seed in range(8):
            frame, _ = env.reset(seed=seed, options={"case": case})
            _, reward, done, _, _ = env.step(grocery_policy(frame))
            assert done and reward == 1


def test_trailing_action_and_call_limit():
    trace = collect("pocket-cube")
    trace["actions"].append(0)
    with pytest.raises(ValueError, match="follows the end"):
        replay(trace)
    trace = collect("dockyard")
    trace["actions"] = [[0, 0, 0.2]] * 36
    grade = replay(trace)
    assert (
        grade["truncated"] and grade["score"] == 0 and grade["reason"] == "call limit"
    )


def test_cli_writes_loss_even_when_input_claims_a_win(tmp_path, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    trace = collect("grocery", seed=42)
    other = [
        i + 1
        for i, ok in enumerate(trace["actions"][0]["eligible"])
        if ok and i + 1 != trace["actions"][0]["join"]
    ]
    trace["actions"][0]["join"] = other[0]
    trace["verdict"] = {"score": 1}
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(trace))
    output = tmp_path / "replay"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "worlds.headless",
            "--replay",
            str(path),
            "--no-video",
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1 and "slower eligible lane" in result.stdout
    assert json.loads((output / "grocery.json").read_text())["verdict"]["score"] == 0


def test_movie_decodes_and_reports_the_same_grade(tmp_path):
    ffmpeg = pytest.importorskip("imageio_ffmpeg")
    from worlds.headless.movie import write_movie

    trace = collect("spacewalk")
    movie = tmp_path / "spacewalk.mp4"
    assert write_movie(movie, trace) == replay(trace)
    frames = ffmpeg.read_frames(str(movie))
    try:
        metadata = next(frames)
        assert metadata["size"] == (960, 540) and metadata["codec"] == "h264"
        first = next(frames)
        assert any(frame != first for frame in frames)
    finally:
        frames.close()


def test_hotel_spectator_sees_recorded_packing_mistakes():
    pytest.importorskip("imageio_ffmpeg")
    from worlds.headless import replay_with_state
    from worlds.headless.movie import action_frames

    trace = collect("hotel")
    trace["actions"] = [1] * 12
    visited = []

    def visit(env, step, action, obs, info):
        frames = list(action_frames("hotel", env, step, action, obs, info))
        image, label, progress, _ = frames[-1]
        assert image.size == (960, 540)
        assert progress == f"Reviewed {step}/12   ·   Packed {step}"
        if step:
            assert label == f"Pack · {env.order[step - 1]}"
            assert frames[0][0].tobytes() != image.tobytes()
        visited.append(step)

    grade = replay_with_state(trace, visit)
    assert visited == list(range(13))
    assert grade == replay(trace)
    assert grade["score"] == 0 and "Bath towel" in grade["info"]["extra"]
