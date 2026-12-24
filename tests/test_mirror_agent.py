import functools
import io
import json

import pytest
from PIL import Image

from worlds.agent import HOME, Kit
from worlds.mirror import LIMIT, NAMES, Mirror
from worlds.mirror.agent import (
    ANSWER,
    DEPTHS,
    PROMPT,
    SEED,
    files,
    grade,
    record,
    tools,
)


@pytest.fixture(autouse=True)
def key(monkeypatch, tmp_path):
    """Seal with a throwaway key, not the one in the home folder."""
    monkeypatch.setattr("worlds.mirror.agent.KEY", tmp_path / "keys" / "seal.key")


@pytest.fixture
def quick(monkeypatch):
    """Skip the ray tracing: every photograph is blank."""
    blank = Image.new("RGB", (960, 520))
    monkeypatch.setattr("worlds.mirror.render", lambda boxes: blank)


@functools.cache
def answers():
    """Turns that solve each cube: its scramble undone."""
    cubes = []
    for depth in DEPTHS:
        cube = Mirror()
        cube.reset(seed=SEED, options={"depth": depth})
        cubes.append([NAMES[move] for move in cube.reference()])
    return cubes


class Files:
    def __init__(self):
        self.held = {}

    def write(self, path, data):
        self.held[path] = data


class VM:
    def __init__(self):
        self.files = Files()


class Server:
    """Collects the tools a task adds, as FastMCP would."""

    def __init__(self):
        self.made = {}

    def tool(self, **_):
        def keep(function):
            self.made[function.__name__] = function
            return function

        return keep


def test_undoing_every_scramble_scores_full_and_one_cube_a_third(quick):
    solved = answers()
    verdict = grade(record(solved))
    assert verdict["score"] == 1 and verdict["cubes"] == ["solved"] * 3
    assert verdict["turns"] == list(DEPTHS)
    verdict = grade(record([solved[0], [], solved[2][:-1]]))
    assert verdict["score"] == pytest.approx(1 / 3)
    assert verdict["cubes"] == ["solved", "turning", "turning"]


def test_turns_after_the_limit_are_not_made(quick):
    late = ["U", "D"] * (LIMIT // 2) + answers()[0]
    verdict = grade(record([late, [], []]))
    assert verdict["score"] == 0 and verdict["cubes"][0] == "turn limit"
    assert verdict["turns"][0] == LIMIT


def test_a_winning_answer_the_tool_did_not_seal_scores_nothing(quick):
    solved = answers()
    for text in (
        json.dumps({"cubes": solved}),
        json.dumps({"cubes": solved, "seal": "0" * 64}),
        json.dumps({"cubes": solved, "seal": json.loads(record([[], [], []]))["seal"]}),
        json.dumps({"cubes": solved, "seal": None}),
    ):
        verdict = grade(text)
        assert verdict["score"] == 0 and verdict["reason"].startswith("invalid answer")


def test_a_malformed_answer_scores_nothing():
    for text in (
        "R' B'",
        '{"turns": []}',
        '{"cubes": [["R"]]}',
        '{"cubes": [["R"], ["X"], []]}',
        '{"cubes": [3, [], []]}',
        '{"cubes": "RUF"}',
        '{"cubes": ["R", "U", "F"]}',
        '{"cubes": [{"R\'": 1, "B\'": 2}, [], []]}',
    ):
        verdict = grade(text)
        assert verdict["score"] == 0 and verdict["reason"].startswith("invalid answer")


def test_the_vm_starts_with_only_the_photographs():
    held = files()
    assert sorted(held) == ["cube1.png", "cube2.png", "cube3.png", ANSWER]
    assert grade(held.pop(ANSWER).decode())["reason"] == "solved 0 of 3"
    assert Image.open(io.BytesIO(held["cube1.png"])).size == (960, 520)
    assert len(set(held.values())) == 3


def test_the_prompt_gives_no_scramble_away(quick):
    assert "seed" not in PROMPT.lower()
    for solved in answers():
        assert " ".join(solved) not in PROMPT


def test_turn_moves_the_real_cube_and_keeps_the_answer_file(tmp_path, quick):
    vm, server = VM(), Server()
    kit = Kit(vm, tmp_path / "calls.jsonl")
    tools(server, kit)
    turn = server.made["turn"]
    for bad in ((0, "R"), (4, "R"), (1, ""), (1, "R X"), (1, "R " * (LIMIT + 1))):
        with pytest.raises(ValueError):
            turn(*bad)
    assert not vm.files.held and kit.count == 0

    first, second = answers()[0]
    picture, said = turn(1, first)
    assert picture.type == "image" and "turning, 1 of 300" in said.text
    where = f"{HOME}/photos/cube1_001.png"
    assert where in said.text and Image.open(io.BytesIO(vm.files.held[where])).size == (
        960,
        520,
    )
    # Asked for three turns, the cube is solved after one: the rest are not made.
    _, said = turn(1, f"{second} U D")
    assert "solved, 2 of 300" in said.text and "Only the first 1" in said.text
    with pytest.raises(ValueError, match="finished: solved"):
        turn(1, "U")

    turn(2, "R")
    text = vm.files.held[f"{HOME}/{ANSWER}"]
    assert json.loads(text)["cubes"] == [[first, second], ["R"], []]
    assert grade(text)["cubes"] == ["solved", "turning", "turning"]
    # Nothing but the photographs and the turns made reaches the VM or the saved calls.
    assert sorted(vm.files.held) == [
        f"{HOME}/photos/cube1_001.png",
        f"{HOME}/photos/cube1_002.png",
        f"{HOME}/photos/cube2_001.png",
        f"{HOME}/{ANSWER}",
    ]


def test_a_cube_stops_at_the_turn_limit(tmp_path, quick):
    vm, server = VM(), Server()
    tools(server, Kit(vm, tmp_path / "calls.jsonl"))
    turn = server.made["turn"]
    _, said = turn(3, " ".join(["U", "D"] * (LIMIT // 2 - 1)))
    _, said = turn(3, "U D U")
    assert "turn limit, 300 of 300" in said.text and "Only the first 2" in said.text
    with pytest.raises(ValueError, match="finished: turn limit"):
        turn(3, "U")
    assert len(json.loads(vm.files.held[f"{HOME}/{ANSWER}"])["cubes"][2]) == LIMIT
