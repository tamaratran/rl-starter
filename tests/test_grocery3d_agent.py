import asyncio
import json

import pytest
from mcp.server.fastmcp import FastMCP

from worlds.agent import HOME, Kit
from worlds.grocery3d import LIMIT, MOVES, Grocery3D, solve
from worlds.grocery3d.agent import PROMPT, SEEDS, SHOPS, files, grade, tools


def best(seed):
    env = Grocery3D()
    env.reset(seed=seed)
    return [MOVES[move] for move in solve(env)]


class Files:
    def __init__(self):
        self.saved = {}

    def write(self, path, data):
        self.saved[path] = data


class VM:
    def __init__(self):
        self.files = Files()


@pytest.fixture
def world(tmp_path):
    server, kit = FastMCP("vm"), Kit(VM(), tmp_path / "calls.jsonl")
    tools(server, kit)

    def call(tool, **given):
        return asyncio.run(server.call_tool(tool, given))

    return call, kit


def test_the_reference_shopper_wins_every_shop():
    verdict = grade(json.dumps({"shops": [best(seed) for seed in SEEDS]}))
    assert verdict["score"] == 1 and verdict["shops"] == ["fastest lane"] * SHOPS


def test_joining_where_you_stand_loses_and_partial_wins_count():
    assert grade(json.dumps({"shops": [["join"]] * SHOPS}))["score"] < 0.5
    half = [best(seed) if seed < 3 else [] for seed in SEEDS]
    verdict = grade(json.dumps({"shops": half}))
    assert verdict["score"] == 0.5 and verdict["shops"][3:] == ["joined no lane"] * 3


def test_the_last_move_joins_the_lane_you_are_at():
    walked = grade(json.dumps({"shops": [["left"] * LIMIT] * SHOPS}))
    assert "joined no lane" not in walked["shops"]


def test_a_malformed_answer_scores_nothing():
    for text in ("", "[]", '{"lanes": []}', '{"shops": [["join"]]}', '{"shops": 3}'):
        assert grade(text)["score"] == 0
    bad = [["join", "left"], ["up"], "join", [2], ["left"] * (LIMIT + 1), None]
    verdict = grade(json.dumps({"shops": bad}))
    assert verdict["score"] == 0 and verdict["shops"] == ["invalid moves"] * SHOPS


def test_the_tools_show_the_shop_and_save_the_picture_in_the_vm(world):
    call, kit = world
    picture, text = call("see", shop=1)
    assert picture.type == "image" and "moves left" in text.text
    assert f"{HOME}/views/shop1_00.png" in kit.vm.files.saved
    call("step", shop=1, move="right")
    assert f"{HOME}/views/shop1_01.png" in kit.vm.files.saved
    assert kit.count == 2 and len(kit.log.read_text().splitlines()) == 2


def test_the_tools_keep_the_move_limit_and_give_no_verdict(world):
    call, kit = world
    for _ in range(LIMIT):
        _, text = call("step", shop=2, move="left")
    assert "over" in text.text
    with pytest.raises(Exception, match="over"):
        call("step", shop=2, move="right")
    _, text = call("step", shop=3, move="join")
    log = kit.log.read_text().lower()
    for word in ("fastest", "slower", "closed", "serve you", "wait", "seed"):
        assert word not in log
    assert set(kit.vm.files.saved) == {
        p for p in kit.vm.files.saved if p.endswith(".png")
    }


def test_nothing_but_the_prompt_is_given_up_front():
    from worlds.grocery3d.people import RULES

    assert RULES in PROMPT
    assert files() == {}
    assert "seed" not in PROMPT.lower()
