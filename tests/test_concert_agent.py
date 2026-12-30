import json
import re

import pytest

from worlds.agent import HOME, Kit
from worlds.bench.extra import CROWD_LIMIT
from worlds.concert3d import Concert3D, agent
from worlds.concert3d.solver import solve


class Files:
    def __init__(self):
        self.held = {}

    def write(self, path, data):
        self.held[path] = data


class VM:
    def __init__(self):
        self.files = Files()


class Server:
    """Stands in for the MCP server: keeps the tools by name."""

    def __init__(self):
        self.made = {}

    def tool(self, **_):
        return lambda call: self.made.setdefault(call.__name__, call)


@pytest.fixture(autouse=True)
def secret(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "KEY", tmp_path / "seal.key")


def start(tmp_path):
    server, kit = Server(), Kit(VM(), tmp_path / "calls.jsonl")
    agent.tools(server, kit)
    return server.made, kit


def winning(seed=0):
    env = Concert3D()
    env.reset(seed=seed)
    return solve(env)


def test_the_walk_made_with_the_tool_is_what_is_graded(tmp_path):
    made, kit = start(tmp_path)
    for command in winning():
        picture, text = made["walk"](*command)
    assert "met friend" in text.text and picture.type == "image"
    held = kit.vm.files.held
    assert f"{HOME}/views/001.png" in held
    verdict = agent.grade(held[f"{HOME}/walk.json"].decode())
    assert verdict["score"] == 1 and verdict["reason"] == "met friend"
    with pytest.raises(ValueError):
        made["walk"](0, 1)  # the walk is over


def test_a_walk_that_never_finds_the_friend_loses(tmp_path):
    assert agent.grade(agent.files()["walk.json"].decode())["score"] == 0
    made, kit = start(tmp_path)
    for _ in range(agent.LIMIT):
        made["walk"](10, 0)
        if "over" in json.loads(kit.log.read_text().splitlines()[-1])["text"]:
            break
    verdict = agent.grade(kit.vm.files.held[f"{HOME}/walk.json"].decode())
    assert verdict["score"] == 0 and verdict["reason"] in ("out of time", "call limit")


def test_looking_costs_nothing_and_the_limit_is_the_benchmarks(tmp_path):
    made, kit = start(tmp_path)
    first = made["view"]()[1].text
    assert made["view"]()[1].text == first and first.startswith("0 of 40")
    assert json.loads(kit.vm.files.held[f"{HOME}/walk.json"])["commands"] == []
    assert agent.LIMIT == CROWD_LIMIT


def test_a_restarted_server_carries_on_the_same_walk(tmp_path):
    made, _ = start(tmp_path)
    made["walk"](20, 1.5)
    after = made["view"]()[1].text
    again, _ = start(tmp_path)
    assert again["view"]()[1].text == after


def test_the_vm_gets_only_pictures_and_the_sealed_commands(tmp_path):
    made, kit = start(tmp_path)
    made["view"]()
    made["walk"](0, 2)
    held = kit.vm.files.held
    assert set(held) == {
        f"{HOME}/views/000.png",
        f"{HOME}/views/001.png",
        f"{HOME}/walk.json",
    }
    assert set(json.loads(held[f"{HOME}/walk.json"])) == {"commands", "seal"}
    told = r"\d+ of 40 commands used; [\d.]+ s left; you have walked into \d+ of 5 people\. Saved in"
    for row in kit.log.read_text().splitlines():
        assert re.match(told, json.loads(row)["text"])


def test_a_walk_the_agent_wrote_itself_scores_nothing():
    won = winning()
    real = json.loads(agent.record(won))
    assert agent.grade(json.dumps(real))["score"] == 1
    forged = [
        json.dumps({"commands": won}),
        json.dumps({"commands": won, "seal": "0" * 64}),
        json.dumps({"commands": won, "seal": json.loads(agent.record([]))["seal"]}),
        json.dumps(real | {"commands": [*won, [0, 1]]}),
        agent.record(winning(1), seed=1),  # a walk made in another round's hall
        json.dumps({"commands": "north", "seal": 3}),
        "[]",
        "not json",
    ]
    for text in forged:
        assert agent.grade(text)["score"] == 0


def test_a_failed_write_to_the_vm_does_not_lose_the_walk(tmp_path):
    made, kit = start(tmp_path)
    won = winning()
    for command in won[:-1]:
        made["walk"](*command)
    write, kit.vm.files.write = kit.vm.files.write, None
    with pytest.raises(TypeError):
        made["walk"](*won[-1])
    kit.vm.files.write = write
    made["view"]()
    assert agent.grade(kit.vm.files.held[f"{HOME}/walk.json"].decode())["score"] == 1
