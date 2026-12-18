import asyncio
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

pytest.importorskip("mcp")
from worlds.grocery import GroceryCheckout, Lane, Shopper, selection
from worlds.grocery_mcp import Task, create_server, replay


def test_gym_and_express_item_limit():
    env = gym.make("Whim/GroceryCheckout-v0")
    check_env(env.unwrapped, skip_render_check=True)
    lane = Lane("Express", 10, False, True, 2)
    assert lane.accepts(10, "cash") and not lane.accepts(11, "card")
    assert not Lane("Cashier", None, False, False, 0).accepts(1, "cash")
    assert not Lane("Self", None, True, True, 1).accepts(1, "cash")

    # Wait time scales with queue items, bagger speed, self-checkout, and assist delay.
    q = (Shopper(items=12), Shopper(items=8))
    standard = Lane("Cashier", None, False, True, queue=q)
    bagged = Lane("Cashier", None, False, True, queue=q, has_bagger=True)
    delayed = Lane("Cashier", None, False, True, queue=q, assist_light=True)
    self_co = Lane("Self-checkout", None, True, True, queue=q)
    assert bagged.wait < standard.wait < self_co.wait
    assert delayed.wait == standard.wait + 90


@pytest.mark.parametrize(
    ("lanes", "join", "reason"),
    [
        ([5, 1], 5, "checkout complete"),
        ([5, 1], 1, "slower eligible lane"),
        ([5], 5, "eligible list incorrect"),
        ([1, 2, 5], 5, "eligible list incorrect"),
        ([1, 5], 3, "ineligible lane"),
    ],
)
def test_checkout_and_replay(lanes, join, reason):
    env = GroceryCheckout()
    start, _ = env.reset(seed=42)
    frame, reward, done, truncated, info = env.step(selection(lanes, join))
    assert done and not truncated and not np.array_equal(start, frame)
    assert info["reason"] == reason and reward == (reason == "checkout complete")
    with pytest.raises(RuntimeError):
        env.step(selection(lanes, join))
    trace = {
        "case": "cash-cart",
        "seed": 42,
        "score": 1,
        "actions": [{"eligible_lanes": lanes, "join_lane": join}],
    }
    replayed, grade = replay(trace)
    assert np.array_equal(frame, replayed)
    assert grade["score"] == reward and grade["reason"] == reason


def test_grocery_mcp_locks_after_one_valid_submission(tmp_path):
    task = Task.load(Path(__file__).parents[1] / "evals/grocery/visual.json")
    output = tmp_path / "trace.json"
    server = create_server(task, output, "test", "test")

    async def run():
        assert {tool.name for tool in await server.list_tools()} == {
            "observe",
            "checkout",
        }
        initial = await server.call_tool("observe", {})
        assert len(initial) == 1 and initial[0].mimeType == "image/png"
        from mcp.server.fastmcp.exceptions import ToolError

        with pytest.raises(ToolError, match="once"):
            await server.call_tool(
                "checkout", {"eligible_lanes": [1, 1], "join_lane": 1}
            )
        assert replay(json.loads(output.read_text()))[1]["reason"] == "incomplete"
        action = {"eligible_lanes": [1, 5], "join_lane": 5}
        finished = await server.call_tool("checkout", action)
        assert finished[0].data != initial[0].data and "ended" in finished[1].text
        with pytest.raises(ToolError, match="already"):
            await server.call_tool("checkout", action)
        trace = json.loads(output.read_text())
        assert trace["actions"] == [action] and replay(trace)[1]["score"] == 1

    asyncio.run(run())
