import json
from types import SimpleNamespace

import pytest
from mcp.server.fastmcp import FastMCP

from worlds.agent import HOME, Kit
from worlds.hotelroom import MOVES, HotelRoom, agent, solve


class Files:
    """A stand-in for the VM's files that records what is written."""

    def __init__(self):
        self.held = {}

    def write(self, path, data):
        self.held[path] = data


@pytest.fixture(autouse=True)
def key(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "KEY", tmp_path / "key")
    monkeypatch.delenv("AGENT_ROUND", raising=False)


def reference(round):
    env = HotelRoom()
    env.reset(seed=agent.ROUNDS[round])
    return [[MOVES[move], x, y] for move, x, y in solve(env)]


def stay(round, moves):
    return json.dumps({"moves": moves, "seal": agent.seal(round, moves)})


def test_detailed_room_distinguishes_the_two_red_hats():
    from worlds.hotelroom.walk import geometry

    env = HotelRoom()
    env.reset(seed=1)
    room = geometry(env.state(), visible_wall="wardrobe")
    crowns = [
        part for part in room["solids"]
        if part.get("item") == "hat" and part["kind"] == "can" and part["wide"] == 31
    ]
    assert len(crowns) == 2
    assert crowns[0]["color"] == crowns[1]["color"]
    plain, striped = sorted(crowns, key=lambda part: part["anchor"][1])
    assert "stripes" not in plain
    assert striped["stripes"]["gap"] == 9
    assert striped["stripes"]["direction"] == [0, 1, 0]


def test_only_a_sealed_finished_stay_with_the_right_things_wins(monkeypatch):
    moves = reference(2)
    monkeypatch.setenv("AGENT_ROUND", "2")
    assert agent.grade(stay(2, moves)) == {
        "score": 1.0,
        "reason": "packed everything",
        "room": 2,
        "moves": len(moves),
    }
    assert agent.grade(stay(2, moves[:-1]))["reason"] == "stopped before checking out"
    early = agent.grade(stay(2, [["check out", 0, 0]]))
    assert (early["score"], early["reason"]) == (0.0, "left something behind")
    forged = json.dumps({"moves": moves, "seal": "0" * 64})
    assert agent.grade(forged)["reason"].startswith("invalid answer")
    monkeypatch.setenv("AGENT_ROUND", "3")  # sealed for another room
    assert agent.grade(stay(2, moves))["score"] == 0.0


def test_the_tools_play_the_room_and_write_the_graded_file(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_ROUND", "1")
    folder = tmp_path / "codex" / "gpt-6.3-astra-20270101-000000"
    folder.mkdir(parents=True)
    vm = SimpleNamespace(files=Files())
    server = FastMCP("vm")
    agent.tools(server, Kit(vm, folder / "calls.jsonl"))
    tools = server._tool_manager._tools
    see, move = tools["see"].fn, tools["move"].fn
    _, words = see()
    assert words.text.startswith("You brought:") and "Move 1 of at most 60" in words.text
    assert "quake" not in agent.PROMPT and "desk" not in agent.PROMPT
    for name, x, y in reference(1):
        shown = move(name, x, y)
    assert shown[1].text.startswith("The stay is over.")
    with pytest.raises(ValueError):
        move("look left")
    assert agent.grade(vm.files.held[f"{HOME}/{agent.ANSWER}"])["score"] == 1.0
