import json
from types import SimpleNamespace

import pytest

from worlds.agent import HOME, Kit
from worlds.spacewalk3d import MOVES, Spacewalk3D, agent, solve
from worlds.spacewalk3d.scene import SITES


@pytest.fixture(autouse=True)
def key(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "KEY", tmp_path / "key" / "agent.key")
    monkeypatch.delenv("AGENT_ROUND", raising=False)


def won(seed):
    env = Spacewalk3D()
    env.reset(seed=seed)
    return [MOVES[a] for a in solve(env)]


class Server:
    def __init__(self):
        self.made = {}

    def tool(self, **_):
        return lambda call: self.made.setdefault(call.__name__, call)


def start(tmp_path, name="gpt-6.3-astra-20270101-000000"):
    """The task's tools, with a stand-in VM that only records what is written to it."""
    folder = tmp_path / "codex" / name
    folder.mkdir(parents=True)
    written = {}
    vm = SimpleNamespace(files=SimpleNamespace(write=written.__setitem__))
    server = Server()
    agent.tools(server, Kit(vm, folder / "calls.jsonl"))
    return server.made, written, folder


@pytest.mark.parametrize("seed", range(agent.SEEDS))
def test_the_reference_walk_wins(seed, monkeypatch):
    monkeypatch.setenv("AGENT_ROUND", str(seed))
    verdict = agent.grade(agent.sealed(seed, won(seed)))
    assert (
        verdict["score"] == 1
        and verdict["reason"] == "back inside"
        and verdict["seed"] == seed
    )


def test_a_walk_that_does_not_get_back_loses():
    moves = won(0)
    assert agent.grade(agent.sealed(0, moves[:-1]))["score"] == 0
    assert (
        agent.grade(agent.sealed(0, ["coast"] * 200))["reason"] == "ran out of oxygen"
    )
    assert agent.grade(agent.sealed(0, ["latch"]))["reason"] == "on the walk"


def test_a_file_the_tool_did_not_write_scores_nothing():
    moves = won(0)
    real = json.loads(agent.sealed(0, moves[:5]))
    forged = [
        json.dumps({"moves": moves}),
        json.dumps({"moves": moves, "seal": "0" * 64}),
        json.dumps({"moves": moves, "seal": real["seal"]}),
        json.dumps({"moves": moves, "seal": 7}),
        json.dumps({"moves": ["jump"], "seal": real["seal"]}),
        json.dumps({"moves": "coast", "seal": real["seal"]}),
        json.dumps([1, 2]),
        "not json",
        "",
    ]
    for text in forged:
        verdict = agent.grade(text)
        assert verdict["score"] == 0 and verdict["reason"].startswith("invalid answer")


def test_flying_the_reference_walk_through_the_tool_wins(tmp_path):
    made, written, folder = start(tmp_path)
    moves = won(0)
    for at in range(0, len(moves), agent.BURST):
        _, text = made["fly"](moves[at : at + agent.BURST])
    assert text.text.endswith(
        f"The walk is over. Saved in the VM at {HOME}/views/{len(moves):03d}.png"
    )
    assert agent.grade(written[f"{HOME}/walk.json"])["score"] == 1
    assert json.loads((folder / "flown.json").read_text())["seed"] == 0
    with pytest.raises(ValueError, match="over"):
        made["fly"](["coast"])


def test_nothing_sent_to_the_vm_or_the_agent_says_where_the_panel_is(tmp_path):
    made, written, folder = start(tmp_path)
    made["view"]()
    made["fly"](["turn left", "thrust forward"])
    names = sorted(written)
    assert names == [
        f"{HOME}/views/000.png",
        f"{HOME}/views/002.png",
        f"{HOME}/walk.json",
    ]
    assert set(json.loads(written[f"{HOME}/walk.json"])) == {"moves", "seal"}
    assert all(written[name][:4] == b"\x89PNG" for name in names[:2])
    rows = [
        json.loads(row) for row in (folder / "calls.jsonl").read_text().splitlines()
    ]
    for row in rows:
        assert "seed" not in row["text"] and "site" not in row["text"]
    assert not agent.files()
    for word in ("seed", *(str(point) for point, _ in SITES)):
        assert word not in agent.PROMPT


def test_view_is_free_and_fly_keeps_the_benchmarks_limits(tmp_path):
    made, written, _ = start(tmp_path)
    for _ in range(3):
        made["view"]()
    assert f"{HOME}/walk.json" not in written
    for _ in range(agent.LOOKS):
        made["fly"](["turn left"])
    with pytest.raises(ValueError, match="fly calls"):
        made["fly"](["turn left"])
    assert len(json.loads(written[f"{HOME}/walk.json"])["moves"]) == agent.LOOKS


def test_the_round_alone_picks_the_walk(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_ROUND", "3")
    made, written, folder = start(tmp_path)
    moves = won(3)
    for at in range(0, len(moves), agent.BURST):
        made["fly"](moves[at : at + agent.BURST])
    assert json.loads((folder / "flown.json").read_text())["seed"] == 3
    assert agent.grade(written[f"{HOME}/walk.json"])["score"] == 1
    monkeypatch.setenv("AGENT_ROUND", "2")
    assert agent.grade(written[f"{HOME}/walk.json"])["score"] == 0


def test_a_round_the_benchmark_does_not_have_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_ROUND", str(agent.SEEDS))
    with pytest.raises(ValueError, match="rounds 0 to 5"):
        start(tmp_path)
    with pytest.raises(ValueError, match="rounds 0 to 5"):
        agent.grade(agent.sealed(0, ["coast"]))
