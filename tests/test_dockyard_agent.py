import json
from types import SimpleNamespace

import pytest

from worlds.agent import HOME, Kit
from worlds.dockyard3d import Dockyard3DEnv, agent
from worlds.dockyard3d.controls import drive_to_controls


class Files:
    """Stands in for the VM: keeps what is written to it."""

    def __init__(self):
        self.saved = {}

    def write(self, path, data):
        self.saved[path] = data


class Server:
    """Stands in for the MCP server: keeps the tools a task adds."""

    def __init__(self):
        self.made = {}

    def tool(self, **_):
        return lambda tool: self.made.setdefault(tool.__name__, tool)


def room(tmp_path, monkeypatch, round=None):
    if round is None:
        monkeypatch.delenv("AGENT_ROUND", raising=False)
    else:
        monkeypatch.setenv("AGENT_ROUND", str(round))
    files, server = Files(), Server()
    agent.tools(server, Kit(SimpleNamespace(files=files), tmp_path / "calls.jsonl"))
    return files, server.made


def winning(round):
    """The commands of a drive that parks, taken from the yard's own reference."""
    case, seed = agent.ROUNDS[round]
    env = Dockyard3DEnv()
    env.reset(seed=seed, options={"case": case})
    rows = []
    for action in env.reference:
        rows.append(drive_to_controls(action, default_gear=env.gear))
        env.step(rows[-1])
        if env.done:
            break
    assert env.info()["success"]
    return rows


@pytest.mark.parametrize("round", [0, 4, 8])
def test_a_drive_that_parks_scores_one(tmp_path, monkeypatch, round):
    files, made = room(tmp_path, monkeypatch, round)
    for row in winning(round):
        made["drive"](**row)
    verdict = agent.grade(files.saved[f"{HOME}/drive.json"])
    assert (verdict["score"], verdict["reason"]) == (1.0, "parked")
    assert (verdict["case"], verdict["seed"]) == agent.ROUNDS[round]
    with pytest.raises(ValueError, match="over"):
        made["drive"](**winning(round)[0])


def test_a_crash_and_an_unfinished_drive_score_nothing(tmp_path, monkeypatch):
    files, made = room(tmp_path, monkeypatch)
    made["drive"](gear="R", steer_deg=0, gas=1, brake=0, seconds=2)
    verdict = agent.grade(files.saved[f"{HOME}/drive.json"])
    assert (verdict["score"], verdict["reason"]) == (0.0, "stopped before parking")
    for _ in range(agent.LIMIT - 1):
        try:
            made["drive"](gear="R", steer_deg=32, gas=1, brake=0, seconds=2)
        except ValueError:
            break
    verdict = agent.grade(files.saved[f"{HOME}/drive.json"])
    assert verdict["score"] == 0 and verdict["reason"] not in (
        "parked",
        "stopped before parking",
    )


def test_a_drive_that_was_not_made_scores_nothing(tmp_path, monkeypatch):
    files, made = room(tmp_path, monkeypatch)
    made["drive"](gear="R", steer_deg=0, gas=0.5, brake=0, seconds=1)
    seal = json.loads(files.saved[f"{HOME}/drive.json"])["seal"]
    forged = json.dumps({"commands": winning(0), "seal": seal})
    assert agent.grade(forged) == {
        "score": 0.0,
        "reason": "invalid answer: drive.json is not the drive that was made",
    }


def test_a_malformed_answer_scores_nothing():
    rows = winning(0)
    for text in (
        "",
        "[]",
        '{"commands": []}',
        json.dumps({"commands": rows}),
        json.dumps({"commands": [[0, -2, 2]], "seal": "x"}),
        json.dumps({"commands": [rows[0] | {"gas": 3}], "seal": "x"}),
        json.dumps({"commands": rows * 9, "seal": agent.seal(0, rows * 9)}),
    ):
        assert agent.grade(text)["score"] == 0


def test_tools_show_the_cab_and_nothing_about_where_the_truck_is(tmp_path, monkeypatch):
    files, made = room(tmp_path, monkeypatch, 3)
    picture, words = made["cab"]()
    assert picture.type == "image" and f"{HOME}/views/00.png" in files.saved
    assert words.text.startswith("0.0 s driven. Command 1 of at most 36 is next.")
    picture, words = made["drive"](gear="R", steer_deg=5, gas=0.5, brake=0, seconds=1)
    assert f"{HOME}/views/01.png" in files.saved
    assert "1.0 s driven. Command 2 of at most 36 is next." in words.text
    saved = json.loads(files.saved[f"{HOME}/drive.json"])
    assert set(saved) == {"commands", "seal"}
    row = json.loads((tmp_path / "calls.jsonl").read_text().splitlines()[-1])
    assert row["tool"] == "drive" and row["given"] == saved["commands"][0]
    for hidden in ("angle", "seed", "pose", "parked", "contact", agent.KEY):
        assert hidden not in words.text + json.dumps(saved)


def test_a_restarted_tool_server_carries_on_the_same_drive(tmp_path, monkeypatch):
    rows = winning(0)
    files, made = room(tmp_path, monkeypatch)
    for row in rows[:3]:
        made["drive"](**row)
    files, made = room(tmp_path, monkeypatch)
    for row in rows[3:]:
        made["drive"](**row)
    assert agent.grade(files.saved[f"{HOME}/drive.json"])["score"] == 1


@pytest.mark.parametrize("round", ["9", "-1"])
def test_a_round_that_does_not_exist_is_refused(tmp_path, monkeypatch, round):
    with pytest.raises(ValueError, match="AGENT_ROUND"):
        room(tmp_path, monkeypatch, round)


def test_a_drive_is_graded_only_in_the_round_it_was_made(tmp_path, monkeypatch):
    files, made = room(tmp_path, monkeypatch, 0)
    for row in winning(0):
        made["drive"](**row)
    text = files.saved[f"{HOME}/drive.json"]
    assert agent.grade(text)["score"] == 1
    monkeypatch.setenv("AGENT_ROUND", "1")
    assert agent.grade(text)["score"] == 0
