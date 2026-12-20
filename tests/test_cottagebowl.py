"""Tests for Whim/CottageBowl-v0 (visual-only 2-bowl hardened version)."""

import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.cottagebowl import LIMIT, MOVES, solve


def _run(env, move_names):
    reward = 0.0
    terminated = False
    truncated = False
    info = {}
    for name in move_names:
        _, reward, terminated, truncated, info = env.step(MOVES.index(name))
        if terminated or truncated:
            break
    return reward, terminated, truncated, info


def test_reference_solver_wins_across_seeds():
    env = gym.make("Whim/CottageBowl-v0").unwrapped
    for seed in range(25):
        obs, _ = env.reset(seed=seed)
        assert obs.shape == (560, 860, 3)
        plan = solve(env)
        assert env.done
        ok, reason = env._grade()
        assert ok, f"seed {seed} failed: {reason} (plan={plan})"
        assert len(plan) <= LIMIT


def test_carryover_burns_gentle_sear_on_high_med():
    env = gym.make("Whim/CottageBowl-v0").unwrapped
    # Find a seed whose bowl 0 is gentle sear
    for seed in range(30):
        env.reset(seed=seed)
        if env.recipes[0]["sear_style"] == "gentle sear":
            break
    r0 = env.recipes[0]
    scoop = "scoop_creamy" if r0["base"] == "creamy" else "scoop_lean"
    seq = [scoop]
    if env.bowls[0]["watery"]:
        seq.append("drain_bowl")
    # High + Med -> 84C, done 5; next non-heat step triggers +1 carryover -> 6 (burnt!)
    seq += ["pan_item_1", "heat_high", "heat_med", "prep_fresh", "plate_pan", "serve"]
    reward, terminated, _, info = _run(env, seq)
    assert terminated
    assert reward == 0.0
    assert "burnt" in info["reason"]


def test_scalding_plate_curdles_cottage_cheese():
    env = gym.make("Whim/CottageBowl-v0").unwrapped
    env.reset(seed=0)
    r0 = env.recipes[0]
    scoop = "scoop_creamy" if r0["base"] == "creamy" else "scoop_lean"
    seq = [scoop]
    if env.bowls[0]["watery"]:
        seq.append("drain_bowl")
    seq += ["pan_item_1", "heat_high", "heat_med", "plate_pan", "serve"]
    reward, terminated, _, info = _run(env, seq)
    assert terminated
    assert reward == 0.0
    assert "curdled" in info["reason"]


def test_undrained_watery_base_fails():
    env = gym.make("Whim/CottageBowl-v0").unwrapped
    env.reset(seed=0)
    # Find whichever bowl is watery (at least one is guaranteed watery)
    watery_idx = 0 if env.bowls[0]["watery"] else 1
    r = env.recipes[watery_idx]
    scoop = "scoop_creamy" if r["base"] == "creamy" else "scoop_lean"
    seq = (["switch_bowl"] if watery_idx == 1 else []) + [scoop, "serve"]
    reward, terminated, _, info = _run(env, seq)
    assert terminated
    assert reward == 0.0
    assert "whey" in info["reason"]


def test_early_finisher_becomes_soggy():
    env = gym.make("Whim/CottageBowl-v0").unwrapped
    env.reset(seed=0)
    r0 = env.recipes[0]
    scoop = "scoop_creamy" if r0["base"] == "creamy" else "scoop_lean"
    seq = [scoop]
    if env.bowls[0]["watery"]:
        seq.append("drain_bowl")
    seq += ["add_finish", "serve"]
    reward, terminated, _, _ = _run(env, seq)
    assert terminated
    assert reward == 0.0
    assert env.bowls[0]["finish_soggy"]


def test_cottagebowl_bench_adapter_with_mock_model(monkeypatch):
    env = gym.make("Whim/CottageBowl-v0").unwrapped
    env.reset(seed=0)
    expected = iter(solve(env))

    def fake_ask(model, prompt, picture, schema, cache):
        return {
            "proposal": {"move": next(expected)},
            "request_hash": "mock-hash",
            "input_tokens": 10,
            "output_tokens": 5,
            "cost": 0.0,
            "seconds": 0.01,
        }

    monkeypatch.setattr(extra, "ask", fake_ask)
    score, reason, reply, details = extra.cottagebowl("mock:test", None, seed=0)
    assert score == 1.0
    assert "perfect" in reason
    assert reply["input_tokens"] > 0
    assert details["actions"][-1] == "serve"


def test_lifecycle_guards():
    env = gym.make("Whim/CottageBowl-v0").unwrapped
    with pytest.raises(RuntimeError):
        env.step(0)
    env.reset(seed=1)
    env.step(MOVES.index("serve"))
    with pytest.raises(RuntimeError):
        env.step(0)
