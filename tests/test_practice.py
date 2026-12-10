import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("mcp")
from worlds.practice import run_practice

ROOT = Path(__file__).parents[1] / "evals"


def test_timeout_grades_on_disk_actions_and_preserves_timeout(tmp_path):
    agent = Mock(version="test", model="test")
    agent.reflect.return_value = "Try an open lane"
    server_paths = []

    def timeout(task, output, notes, **kwargs):
        server_paths.append(output)
        output.write_text(json.dumps({**task, "actions": []}))
        raise subprocess.TimeoutExpired("test", 900)

    agent.run_episode.side_effect = timeout
    report = run_practice(ROOT / "grocery/practice.json", tmp_path / "run", agent)
    assert len(report["trials"]) == 4
    for trial, server_path in zip(report["trials"], server_paths, strict=True):
        # Simulate a late publish to the path originally given to the MCP server.
        # It either fails after cleanup or remains independent of the graded file.
        if server_path.parent.exists():
            server_path.write_text('{"actions": ["late action"]}')
        saved = tmp_path / "run" / trial["trial"] / "attempt.json"
        assert json.loads(saved.read_text())["actions"] == []
        assert trial["verdict"] == {
            "reason": "incomplete",
            "calls": 0,
            "score": 0,
            "agent_timeout_seconds": 900,
        }
    agent.run_episode.side_effect = subprocess.TimeoutExpired("test", 900)
    with pytest.raises(subprocess.TimeoutExpired):
        run_practice(ROOT / "grocery/practice.json", tmp_path / "never-started", agent)


@pytest.mark.parametrize(
    ("world", "scores"),
    [
        ("grocery", [1, 0]),
        ("grocery", [0, 1, 0]),
        ("dockyard", [0, 0, 0, 0]),
    ],
)
def test_trials_notes_and_independent_scoring(tmp_path, world, scores):
    agent = Mock(version="test harness", model="test model")
    agent.reflect.side_effect = [f"lesson {i}" for i in range(3)]
    received = []

    def run(task, output, notes, **kwargs):
        turn = len(received)
        assert notes == [f"lesson {i}" for i in range(turn)]
        received.append(task)
        assert task["claude_code_builtin_tools"] == []
        assert "held_out" not in task
        actions = [{"eligible_lanes": [1, 4], "join_lane": 1}] if scores[turn] else []
        trace = {**task, "actions": actions, "score": 1, "reason": "success"}
        output.write_text(json.dumps(trace))
        return trace

    agent.run_episode.side_effect = run
    destination = tmp_path / "run"
    report = run_practice(ROOT / world / "practice.json", destination, agent)
    assert [r["verdict"]["score"] for r in report["trials"]] == scores
    assert agent.reflect.call_count == len(scores) - 1
    assert received.count(received[0]) == len(scores) - 1
    assert received[-1]["case"] != received[0]["case"]
    assert "note" not in report["trials"][-1]
    assert [
        report[k]
        for k in ("first_try_success", "success_within_budget", "held_out_success")
    ] == [scores[0], max(scores[:-1]), scores[-1]]
    assert json.loads((destination / "report.json").read_text()) == report
    assert all(
        (destination / row["trial"] / "final.png").is_file() for row in report["trials"]
    )
    with pytest.raises(FileExistsError):
        run_practice(ROOT / world / "practice.json", destination, agent)


@pytest.mark.parametrize(
    ("world", "practice_seed", "test_seed"),
    [
        ("dockyard", 42, 42),
        ("grocery", 6, 45),  # Distinct seeds produce identical posted lane signs.
    ],
)
def test_requires_different_start(tmp_path, world, practice_seed, test_seed):
    plan = json.loads((ROOT / world / "practice.json").read_text())
    task = json.loads((ROOT / world / "visual.json").read_text())
    task["seed"] = practice_seed
    (tmp_path / plan["task"]).write_text(json.dumps(task))
    plan["held_out"] = {"case": task["case"], "seed": test_seed}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="must differ"):
        run_practice(path, tmp_path / "run", Mock())
