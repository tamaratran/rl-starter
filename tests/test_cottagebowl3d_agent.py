import importlib
import io
import json

import numpy as np
import pytest

from worlds.cottagebowl3d import LIMIT, MOVES, agent, solve
from worlds.cottagebowl3d.agent import ANSWER, SEED, grade, kitchen, receipt


class Files:
    def __init__(self):
        self.saved = {}

    def write(self, path, data):
        self.saved[path] = data

    def read(self, path, format="text"):
        return self.saved[path]


class Kit:
    """A stand-in for the harness's kit: a VM that only records what is written to it."""

    def __init__(self, uploaded=None):
        self.vm = type("VM", (), {"files": Files()})()
        for name, data in (uploaded or agent.files()).items():
            self.vm.files.write(f"/home/user/{name}", data)
        self.notes = []

    def spend(self):
        pass

    def note(self, tool, given, text, image=None):
        self.notes.append((tool, given, text))

    def shown(self, image):
        return image

    def put(self, path, image):
        data = io.BytesIO()
        image.save(data, "PNG")
        self.vm.files.write(path, data.getvalue())


class Server:
    def __init__(self):
        self.made = {}

    def tool(self, **_):
        return lambda call: self.made.setdefault(call.__name__, call)


def started(kit=None):
    kit, server = kit or Kit(), Server()
    agent.tools(server, kit)
    return kit, server.made


def cook():
    """The reference cook's winning moves in this kitchen, as the tool takes them."""
    return [[MOVES[move], x, y] for move, x, y in solve(kitchen()[0])]


def signed(moves, seed=SEED):
    return json.dumps({"moves": moves, "receipt": receipt(seed, moves)})


def test_the_reference_cook_wins_through_the_tools():
    kit, made = started()
    for step in cook():
        picture, text = made["move"](*step)
    assert picture.size == (960, 640) and "The shift is over" in text.text
    verdict = grade(kit.vm.files.saved[f"/home/user/{ANSWER}"])
    assert verdict["score"] == 1 and verdict["reason"] == "both bowls right"
    with pytest.raises(ValueError):
        made["move"]("wait")


def test_a_bell_rung_on_empty_bowls_loses():
    moves = cook()
    verdict = grade(signed(moves[:2] + moves[-12:]))
    assert verdict["score"] == 0


def test_a_shift_that_never_rings_the_bell_loses():
    assert grade(signed(cook()[:-1])) == {
        "score": 0.0,
        "reason": "never rang the bell",
        "kitchen": SEED,
        "moves": len(cook()) - 1,
    }
    assert grade(signed([["wait", 0, 0]] * LIMIT))["reason"] == "never rang the bell"


def test_moves_that_were_not_played_do_not_pass():
    moves = cook()
    real = json.loads(signed(moves))["receipt"]
    edited = [*moves[:-1], ["wait", 0, 0], moves[-1]]
    for text in (
        json.dumps({"moves": edited, "receipt": real}),
        json.dumps({"moves": moves, "receipt": "0" * 64}),
        json.dumps({"moves": moves}),
        json.dumps({"moves": [["fly", 0, 0]], "receipt": real}),
        json.dumps({"moves": [["use", 9999, 0]], "receipt": real}),
        json.dumps({"moves": [["wait", 0, 0]] * (LIMIT + 1), "receipt": real}),
        json.dumps({"moves": "use", "receipt": real}),
        "[]",
        "not json",
    ):
        verdict = grade(text)
        assert verdict["score"] == 0 and verdict["reason"].startswith("invalid answer")


def test_what_the_tools_return_holds_nothing_hidden():
    kit, made = started()
    made["see"]()
    made["move"]("turn left")
    made["move"]("use", 480, 300)
    texts = [text for _, _, text in kit.notes]
    assert (
        texts[0]
        == "0 of at most 200 moves made. Saved in the VM at /home/user/views/000.png"
    )
    assert (
        texts[2]
        == "2 of at most 200 moves made. Saved in the VM at /home/user/views/002.png"
    )
    saved = kit.vm.files.saved
    assert set(saved) == {f"/home/user/views/00{n}.png" for n in range(3)} | {
        f"/home/user/{ANSWER}"
    }
    assert set(json.loads(saved[f"/home/user/{ANSWER}"])) == {"moves", "receipt"}


def test_seeing_costs_no_move_and_a_restart_does_not_undo():
    kit, made = started()
    for step in cook()[:20]:
        made["move"](*step)
    before = made["see"]()[0]
    assert len(json.loads(kit.vm.files.saved[f"/home/user/{ANSWER}"])["moves"]) == 20
    again = started(kit)[1]
    assert again["see"]()[0].tobytes() == before.tobytes()
    for step in cook()[20:]:
        again["move"](*step)
    assert grade(kit.vm.files.saved[f"/home/user/{ANSWER}"])["score"] == 1


def test_the_prompt_and_the_first_picture_are_what_the_benchmark_gives():
    env, _, info = kitchen()
    assert info["brief"] in agent.PROMPT
    for hidden in ("watery", "seed", str(env.slots)):
        assert hidden not in agent.PROMPT
    assert list(agent.files()) == ["views/000.png"]


def test_the_round_picks_the_kitchen(monkeypatch):
    monkeypatch.setenv("AGENT_ROUND", "3")
    other = importlib.reload(agent)
    try:
        assert other.SEED == 3 and other.kitchen()[2]["brief"] in other.PROMPT
        kit, made = started()
        assert np.array_equal(np.asarray(made["see"]()[0]), kitchen(3)[1])
        made["move"]("wait")
        assert grade(kit.vm.files.saved[f"/home/user/{ANSWER}"])["kitchen"] == 3
    finally:
        monkeypatch.delenv("AGENT_ROUND")
        importlib.reload(agent)


@pytest.mark.parametrize("number", ["-1", "6"])
def test_a_round_that_is_not_a_kitchen_is_refused(monkeypatch, number):
    monkeypatch.setenv("AGENT_ROUND", number)
    try:
        with pytest.raises(ValueError):
            importlib.reload(agent)
    finally:
        monkeypatch.delenv("AGENT_ROUND")
        importlib.reload(agent)
