import json

import pytest

from worlds.agent import CALLS, HOME, Kit
from worlds.labyrinth import Labyrinth, agent, solve


class Files:
    def __init__(self):
        self.saved = {}

    def write(self, path, data):
        self.saved[path] = data


class VM:
    def __init__(self):
        self.files = Files()


class Server:
    """Collects a task's tools the way FastMCP would."""

    def __init__(self):
        self.made = {}

    def tool(self, **_):
        return lambda call: self.made.setdefault(call.__name__, call)


@pytest.fixture(autouse=True)
def key(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "KEY", tmp_path / "key")
    monkeypatch.setenv("AGENT_ROUND", "5")


def start(tmp_path):
    folder = tmp_path / "attempt"
    folder.mkdir(parents=True, exist_ok=True)
    vm, server = VM(), Server()
    agent.tools(server, Kit(vm, folder / "calls.jsonl"))
    return vm, server.made


def winning(board=5):
    env = Labyrinth()
    env.reset(seed=board)
    return [list(tilt) for tilt in solve(env, 0.5)]


def test_the_prompt_starts_with_the_benchmarks_own_rules():
    extra = pytest.importorskip("worlds.bench.extra")
    assert agent.PROMPT.startswith(extra.BOARD_GOAL)
    assert extra.TILTS == agent.TILTS


def test_a_run_that_reaches_the_goal_scores_one():
    tilts = winning()
    assert len(tilts) <= agent.TILTS
    verdict = agent.grade(agent.record(5, tilts))
    assert verdict == {"score": 1.0, "reason": "reached the goal", "board": 5}


def test_losing_runs_score_nothing():
    assert agent.grade(agent.record(5, winning()[:10])) == {
        "score": 0.0,
        "reason": "stopped tilting",
        "board": 5,
    }
    still = agent.grade(agent.record(5, [[0, 0, 0.1]] * agent.TILTS))
    assert still["score"] == 0 and still["reason"] == "ran out of commands"
    slow = agent.grade(agent.record(5, [[0, 0, 2.0]] * 30))
    assert slow["score"] == 0 and slow["reason"] == "ran out of time"


def test_malformed_or_rewritten_answers_score_nothing():
    tilts = winning()
    made = json.loads(agent.record(5, tilts))
    forged = json.dumps(made | {"commands": tilts[:-1] + [[0, 0, 0.1]]})
    moved = json.dumps(made | {"board": 4})
    long = agent.record(5, [[0, 0, 0.1]] * (agent.TILTS + 1))
    wide = agent.record(5, [[2, 0, 0.5]])
    texts = ("", "[]", '{"commands": []}', json.dumps({"board": 5, "commands": tilts}))
    other = agent.record(4, tilts)  # a sealed record of another round's board
    for text in (*texts, forged, moved, long, wide, other):
        verdict = agent.grade(text)
        assert verdict["score"] == 0 and verdict["reason"].startswith(
            "invalid answer"
        ), text


def test_tilting_the_board_writes_a_record_that_wins(tmp_path):
    vm, made = start(tmp_path)
    first = made["board"]()
    assert (
        first[0].mimeType == "image/png"
        and "40 commands and 60.0 seconds" in first[1].text
    )
    assert (
        f"{HOME}/views/00.png" in vm.files.saved
        and f"{HOME}/board.json" not in vm.files.saved
    )
    for tilt in winning():
        shown = made["tilt"](*tilt)
    assert "reached the goal" in shown[1].text
    assert agent.grade(vm.files.saved[f"{HOME}/board.json"])["score"] == 1
    with pytest.raises(ValueError, match="over"):
        made["tilt"](0, 0, 0.1)
    rows = [json.loads(row) for row in (tmp_path / "attempt/calls.jsonl").open()]
    assert [row["tool"] for row in rows] == ["board"] + ["tilt"] * len(winning())
    assert (tmp_path / "attempt/pictures/001.jpg").exists()


def test_nothing_but_pictures_and_the_record_enters_the_vm(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_ROUND", "2")
    vm, made = start(tmp_path)
    made["tilt"](1, 0, 0.5)
    made["board"]()
    assert sorted(vm.files.saved) == [f"{HOME}/board.json", f"{HOME}/views/01.png"]
    record = json.loads(vm.files.saved[f"{HOME}/board.json"])
    assert sorted(record) == ["board", "commands", "stamp"] and record["board"] == 2
    assert agent.files() == {}


def test_the_board_cannot_be_started_again(tmp_path):
    vm, made = start(tmp_path)
    for tilt in winning()[:7]:
        made["tilt"](*tilt)
    vm, made = start(tmp_path)  # Codex starts the tool server a second time
    assert "33 commands" in made["board"]()[1].text
    for tilt in winning()[7:]:
        made["tilt"](*tilt)
    assert agent.grade(vm.files.saved[f"{HOME}/board.json"])["score"] == 1


def test_the_limits_are_the_benchmarks(tmp_path):
    made = start(tmp_path)[1]
    for _ in range(agent.TILTS):
        made["tilt"](0, 0, 0.1)
    with pytest.raises(ValueError, match="ran out of commands"):
        made["tilt"](0, 0, 0.1)
    kit_calls = len((tmp_path / "attempt/calls.jsonl").read_text().splitlines())
    assert kit_calls == agent.TILTS < CALLS


def test_a_failed_vm_write_loses_no_tilt(tmp_path):
    vm, made = start(tmp_path)
    tilts = winning()
    for tilt in tilts[:-1]:
        made["tilt"](*tilt)
    vm.files.write = None
    with pytest.raises(TypeError):
        made["tilt"](*tilts[-1])
    vm, made = start(tmp_path)  # the server starts again, with the VM back
    assert "reached the goal" in made["board"]()[1].text
    assert agent.grade(vm.files.saved[f"{HOME}/board.json"])["score"] == 1
    rows = (tmp_path / "attempt/calls.jsonl").read_text().splitlines()
    assert json.loads(rows[-1])["call"] == len(rows) == len(tilts) + 1


def test_the_key_is_for_this_user_alone():
    agent.stamp(0, [])
    assert agent.KEY.stat().st_mode & 0o077 == 0


def test_the_round_comes_only_from_the_harness(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_ROUND", "3")
    (tmp_path / "board-5").mkdir()
    vm, made = start(tmp_path / "board-5")  # the folder's name picks nothing
    made["tilt"](0, 0, 0.1)
    assert json.loads(vm.files.saved[f"{HOME}/board.json"])["board"] == 3
    assert agent.grade(agent.record(5, winning()))["score"] == 0
    monkeypatch.delenv("AGENT_ROUND")
    assert agent.chosen() == 0
    monkeypatch.setenv("AGENT_ROUND", "6")
    with pytest.raises(ValueError, match="Rounds"):
        start(tmp_path)
