"""Routing and physics replay use injected decisions without API credentials or model weights."""

from worlds.headless import replay
from worlds.orchestration.dockyard import expand
from worlds.orchestration.protocol import episode


def test_failed_test_can_request_one_new_plan_then_submit_from_original_start():
    decisions = iter([0, 1, 1])
    received = []

    def worker(name, prompt, image, schema):
        received.append((name, prompt))
        assert image.mode == "RGB" and schema["type"] == "object"
        duration = 1 if len(received) == 1 else 2
        return {
            "proposal": {
                "moves": [{"steer": 0, "speed": -1, "seconds": duration, "repeat": 1}]
            }
        }

    row = episode("angle", 76, "trained", lambda *_: next(decisions), worker)
    assert [e["action"] for e in row["events"]] == ["spawn", "test", "revise", "submit"]
    assert [r[0] for r in received] == ["astra", "astra"]
    assert "incomplete" in received[1][1]
    assert row["trace"]["actions"] == [[0, -1, 2]]
    assert row["worker_calls"] == 2 and row["tests"] == 1
    assert replay(row["trace"]) == row["trace"]["verdict"]


def test_direct_worker_receives_no_private_test_or_controller_decision():
    def no_decisions(*_):
        raise AssertionError("Direct worker baseline consulted a controller")

    def worker(name, prompt, *_):
        assert name == "fable" and "Previous plan" not in prompt
        return {"proposal": {}}

    row = episode("straight", 76, "fable", no_decisions, worker)
    assert row["worker_calls"] == 1 and row["tests"] == 0
    assert row["trace"]["actions"] == [] and row["trace"]["verdict"]["score"] == 0


def test_malformed_or_over_budget_worker_plan_executes_no_partial_commands():
    move = {"steer": 0, "speed": -1, "seconds": 1, "repeat": 36}
    assert len(expand({"moves": [move]})) == 36
    assert expand({"moves": [move, {**move, "repeat": 1}]}) == []
    for invalid in ({"seconds": float("nan")}, {"speed": True}, {"steer": 33}):
        assert (
            expand({"moves": [{**move, "repeat": 1}, {**move, "repeat": 1, **invalid}]})
            == []
        )
