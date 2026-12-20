"""Tests for the Cottage Cheese Bowl environment."""

import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.cottagebowl import MOVES, CottageBowl, solve


def run_moves(env: CottageBowl, moves: list[str]):
    reward = 0.0
    info = {}
    for move in moves:
        _, reward, terminated, truncated, info = env.step(MOVES.index(move))
        if terminated or truncated:
            return reward, info
    return reward, info


def test_reference_solver_wins_across_seeds():
    env = gym.make("Whim/CottageBowl-v0").unwrapped
    for seed in range(20):
        obs, _ = env.reset(seed=seed)
        assert obs.shape == (560, 860, 3)
        plan = solve(env)
        assert env.done
        ok, reason = env._grade()
        assert ok, f"seed {seed} failed: {reason} ({plan})"
        assert len(plan) <= 18


def test_plating_scorching_pan_curdles_cottage_cheese():
    env = gym.make("Whim/CottageBowl-v0").unwrapped
    env.reset(seed=0, options={"recipe": 0, "watery": False})
    reward, info = run_moves(
        env,
        [
            "scoop_creamy",
            "pan_item_a",
            "heat_high",
            "heat_high",  # 22 + 72 = 94°C (> 78°C curdle threshold)
            "plate_pan",
            "prep_fresh",
            "plate_fresh",
            "add_finish",
            "serve",
        ],
    )
    assert reward == 0.0
    assert "curdled" in info["reason"]


def test_undrained_watery_base_fails():
    env = gym.make("Whim/CottageBowl-v0").unwrapped
    env.reset(seed=0, options={"recipe": 0, "watery": True})
    reward, info = run_moves(
        env,
        [
            "scoop_creamy",
            "pan_item_a",
            "heat_med",
            "heat_med",
            "plate_pan",
            "prep_fresh",
            "plate_fresh",
            "add_finish",
            "serve",
        ],
    )
    assert reward == 0.0
    assert "drained" in info["reason"]


def test_early_finisher_gets_soggy():
    env = gym.make("Whim/CottageBowl-v0").unwrapped
    env.reset(seed=0, options={"recipe": 0, "watery": False})
    reward, info = run_moves(
        env,
        [
            "scoop_creamy",
            "add_finish",
            "pan_item_a",
            "heat_med",
            "heat_med",
            "plate_pan",
            "prep_fresh",
            "plate_fresh",
            "serve",
        ],
    )
    assert reward == 0.0
    assert "soggy" in info["reason"]


def test_unprepped_fresh_topping_fails():
    env = gym.make("Whim/CottageBowl-v0").unwrapped
    env.reset(seed=0, options={"recipe": 0, "watery": False})
    reward, info = run_moves(
        env,
        [
            "scoop_creamy",
            "pan_item_a",
            "heat_med",
            "heat_med",
            "plate_pan",
            "plate_fresh",
            "add_finish",
            "serve",
        ],
    )
    assert reward == 0.0
    assert "not prepped" in info["reason"]


def test_bench_extra_runner_drives_cottagebowl(monkeypatch):
    env = gym.make("Whim/CottageBowl-v0").unwrapped
    env.reset(seed=0)
    plan = iter(solve(env))

    def fake_ask(model, prompt, image, schema, cache, budget=16384):
        return {
            "request_hash": "h",
            "proposal": {"move": next(plan)},
            "input_tokens": 10,
            "output_tokens": 5,
            "cost": 0.0,
            "seconds": 0.0,
        }

    monkeypatch.setattr(extra, "ask", fake_ask)
    score, reason, _, details = extra.cottagebowl("test:m", None, seed=0)
    assert score == 1.0
    assert reason == "perfect cottage cheese bowl"
    assert details["actions"][-1] == "serve"


def test_acting_before_reset_or_after_done_raises():
    env = CottageBowl()
    with pytest.raises(RuntimeError):
        env.step(0)
    env.reset(seed=0)
    solve(env)
    with pytest.raises(RuntimeError):
        env.step(0)
