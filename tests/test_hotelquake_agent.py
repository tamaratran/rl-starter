import json
from types import SimpleNamespace

import pytest
from mcp.server.fastmcp import FastMCP

from worlds.agent import HOME, Kit
from worlds.hotelroom import agent
from worlds.hotelroom.quake import LENGTH, HotelRoomQuake


class Files:
    """A stand-in for the VM's files that records what is written."""

    def __init__(self):
        self.held = {}

    def write(self, path, data):
        self.held[path] = data


@pytest.fixture(autouse=True)
def key(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "KEY", tmp_path / "key")


def onset(round):
    seed, quake = agent.ROUNDS[round]
    env = HotelRoomQuake(quake=quake)
    env.reset(seed=seed)
    return env.onset


def stay(round, names):
    moves = [[name, 0, 0] for name in names]
    return json.dumps(
        {"round": round, "moves": moves, "seal": agent.seal(round, moves)}
    )


def start(tmp_path, attempt="gpt-6.3-astra-20270101-000000"):
    folder = tmp_path / "codex" / attempt
    folder.mkdir(parents=True, exist_ok=True)
    vm = SimpleNamespace(files=Files())
    server = FastMCP("vm")
    agent.tools(server, Kit(vm, folder / "calls.jsonl"))
    tools = server._tool_manager._tools
    return vm.files.held, tools["see"].fn, tools["move"].fn


def test_taking_cover_as_the_shaking_starts_wins():
    wait = onset(0)
    won = agent.grade(stay(0, ["look left"] * wait + ["get under the desk"] * LENGTH))
    assert (won["score"], won["round"]) == (1.0, "shaking 0")


def test_late_cover_scores_half_and_packing_on_or_hiding_for_nothing_loses():
    wait = onset(0)
    late = ["look left"] * (wait + 2) + ["get under the desk"] * (LENGTH - 2)
    assert agent.grade(stay(0, late))["score"] == 0.5
    assert agent.grade(stay(0, ["look left"] * (wait + LENGTH)))["score"] == 0
    assert agent.grade(stay(2, ["check out"]))["score"] == 1.0
    assert (
        agent.grade(stay(2, ["get under the desk", "stand up", "check out"]))["score"]
        == 0
    )


def test_an_unfinished_changed_or_malformed_stay_scores_nothing():
    assert (
        agent.grade(stay(0, ["look left"]))["reason"]
        == "stopped before the stay was over"
    )
    wait = onset(0)
    forged = json.loads(stay(0, ["look left"] * (wait + LENGTH)))
    forged["moves"][wait:] = [["get under the desk", 0, 0]] * LENGTH
    quiet = json.loads(stay(0, ["check out"])) | {"round": 2}
    for text in (
        json.dumps(forged),
        json.dumps(quiet),
        "{}",
        "[]",
        "not json",
        stay(99, []),
    ):
        assert agent.grade(text)["score"] == 0


def test_the_tools_play_the_room_and_the_file_they_write_is_what_is_graded(tmp_path):
    held, see, move = start(tmp_path)
    _, words = see()
    assert (
        words.text.startswith("You brought:") and "Move 1 of at most 60" in words.text
    )
    assert f"{HOME}/views/move_00.png" in held and f"{HOME}/{agent.ANSWER}" not in held
    wait = onset(0)
    for _ in range(wait):
        move("look right")
    for _ in range(LENGTH):
        shown = move("get under the desk")
    assert shown[1].text.startswith("The stay is over.")
    with pytest.raises(ValueError):
        move("stand up")
    assert agent.grade(held[f"{HOME}/{agent.ANSWER}"])["score"] == 1.0
    log = (tmp_path / "codex/gpt-6.3-astra-20270101-000000/calls.jsonl").read_text()
    for text in (
        PROMPT := agent.PROMPT,
        log,
        *(v for v in held.values() if isinstance(v, str)),
    ):
        assert not any(word in text.lower() for word in ("shak", "quake", "onset"))
    assert "earthquake" not in PROMPT.lower()


def test_each_attempt_is_the_next_room_and_a_restart_carries_on(tmp_path):
    held, _, move = start(tmp_path)
    move("look left")
    held, _, move = start(tmp_path)  # the server starts again: no fresh room
    assert len(json.loads(held[f"{HOME}/{agent.ANSWER}"])["moves"]) == 1
    move("look left")
    assert len(json.loads(held[f"{HOME}/{agent.ANSWER}"])["moves"]) == 2
    held, _, move = start(tmp_path, "gpt-6.3-astra-20270101-000100")
    move("look left")
    assert json.loads(held[f"{HOME}/{agent.ANSWER}"])["round"] == 1
    held, _, move = start(tmp_path, "gpt-6.1-terra-20270101-000200")
    move("look left")
    assert json.loads(held[f"{HOME}/{agent.ANSWER}"])["round"] == 0
