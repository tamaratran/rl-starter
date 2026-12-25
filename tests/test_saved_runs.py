"""Saved results regrade offline, and the command line reports what the simulator decided."""

import json
import shutil
import sys
from pathlib import Path

import pytest

import worlds.__main__ as cli
from worlds.backwards import evaluate

SAVED = Path(__file__).resolve().parents[1] / "evals" / "backwards"


def test_saved_backwards_replies_regrade_to_the_committed_results(
    tmp_path, monkeypatch, capsys
):
    shutil.copytree(SAVED / "replies", tmp_path / "replies")
    shutil.copy(SAVED / "runs.jsonl", tmp_path)
    arguments = ["evaluate", "--recorded", "--workers", "fable", "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", arguments)
    evaluate.main()
    assert (tmp_path / "runs.jsonl").read_text() == (SAVED / "runs.jsonl").read_text()
    assert "reversed  11/12" in capsys.readouterr().out


def test_a_missing_or_overlong_program_is_graded_as_an_empty_submission():
    job = ("fable", "stack-machine", "reversed")
    saved = {p.stem: json.loads(p.read_text()) for p in SAVED.glob("replies/*.json")}
    runs = evaluate.listed(SAVED / "runs.jsonl")
    good = evaluate.attempt(job, recorded=saved, saved=runs)
    assert good["success"]
    for proposal in ({}, {"program": 7}, {"program": "x" * (evaluate.LIMIT + 1)}):
        reply = saved[good["request_hash"]] | {"proposal": proposal}
        replies = saved | {good["request_hash"]: reply}
        run = evaluate.attempt(job, recorded=replies, saved=runs)
        assert (run["program"], run["success"]) == ("", False)


@pytest.mark.parametrize(
    "arguments, reward",
    [
        (["Whim/Shop-v0", "--task", "buy", "--seed", "3"], 1.0),
        (["Whim/Marble-v0", "--seed", "3"], 1.0),
        (["Whim/Marble-v0", "--policy", "random", "--seed", "3"], 0.0),
    ],
)
def test_command_line_plays_one_episode(arguments, reward, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["worlds", *arguments])
    cli.main()
    episode = json.loads(capsys.readouterr().out)
    assert episode["total_reward"] == reward
    assert episode["terminated"] or episode["truncated"]


def test_command_line_refuses_a_shop_task_for_another_environment(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["worlds", "Whim/Marble-v0", "--task", "buy"])
    with pytest.raises(SystemExit):
        cli.main()
