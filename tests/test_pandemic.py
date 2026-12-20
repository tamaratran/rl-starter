"""Tests for Whim/Pandemic-v0."""

import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.pandemic import (
    ADJ,
    CITY_CODES,
    COLORS,
    CURE_COST,
    LIMIT,
    MAX_OUTBREAKS,
    MOVES,
    Pandemic,
    solve,
)


def test_graph_has_48_cities_symmetric_and_connected():
    assert len(CITY_CODES) == 48
    for a, nbrs in ADJ.items():
        for b in nbrs:
            assert a in ADJ[b]
    seen = {"atl"}
    stack = ["atl"]
    while stack:
        cur = stack.pop()
        for nxt in ADJ[cur]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    assert seen == set(CITY_CODES)


def test_reference_solver_wins_majority_of_benchmark_seeds():
    env = gym.make("Whim/Pandemic-v0").unwrapped
    wins = 0
    for seed in range(6):
        obs, info = env.reset(seed=seed)
        assert obs.shape == (740, 1120, 3)
        assert info["success"] is False
        plan = solve(env)
        assert env.done
        assert len(plan) <= LIMIT
        wins += int(all(env.cured.values()))
    assert wins >= 5


def test_outbreak_chain_reaction_and_defeat():
    env = Pandemic()
    env.reset(seed=0)
    for c in CITY_CODES:
        for col in COLORS:
            env.cubes[c][col] = 0
    # atl and was are adjacent blue cities
    env.cubes["atl"]["blue"] = 3
    env.cubes["was"]["blue"] = 3
    env.outbreaks = MAX_OUTBREAKS - 2
    env._add_cubes("atl", "blue", 1)
    assert env.outbreaks == MAX_OUTBREAKS
    assert env.loss_reason == f"reached {MAX_OUTBREAKS} outbreaks"


def test_epidemic_increases_rate_infects_bottom_and_reshuffles():
    env = Pandemic()
    env.reset(seed=1)
    old_rate = env.rate_idx
    bottom = env.infection_deck[0]
    old_discard_len = len(env.infection_discard)
    old_deck_len = len(env.infection_deck)

    note = env._resolve_epidemic()
    assert bottom.upper() in note
    assert env.rate_idx == old_rate + 1
    assert env.infection_discard == []
    assert len(env.infection_deck) == old_deck_len + old_discard_len


def test_medic_vs_scientist_treat_and_cure_costs():
    env = Pandemic()
    env.reset(seed=2)
    env.pos["medic"] = "atl"
    env.pos["scientist"] = "atl"
    env.cubes["atl"]["blue"] = 3

    # Medic clears all 3 cubes in one action
    env.active_idx = 0
    env.step(MOVES.index("treat"))
    assert env.cubes["atl"]["blue"] == 0

    # Scientist clears 1 cube when uncured
    env.cubes["atl"]["blue"] = 3
    env.active_idx = 1
    env.actions_left = 4
    env.step(MOVES.index("treat"))
    assert env.cubes["atl"]["blue"] == 2

    # Scientist cures blue with 3 blue cards at Atlanta station
    env.hands["scientist"] = ["atl", "nyc", "lon"]
    env.step(MOVES.index("cure_blue"))
    assert env.cured["blue"] is True
    assert CURE_COST["scientist"] == 3
    assert CURE_COST["medic"] == 4
    assert CURE_COST["researcher"] == 4


def test_build_shuttle_and_researcher_vs_medic_share():
    env = Pandemic()
    env.reset(seed=3)
    env.active_idx = 0  # medic
    env.actions_left = 4
    env.pos["medic"] = "tok"
    env.pos["scientist"] = "tok"
    env.pos["researcher"] = "tok"
    env.hands["medic"] = ["tok", "nyc"]
    env.hands["scientist"] = ["lon"]
    env.hands["researcher"] = ["par"]

    # Build station in Tokyo using tok card
    env.step(MOVES.index("build"))
    assert "tok" in env.stations
    assert "tok" not in env.hands["medic"]

    # Medic cannot share non-Tokyo card nyc, but Researcher CAN share any card (par)
    env.active_idx = 2  # researcher
    env.actions_left = 4
    env.step(MOVES.index("share"))
    assert "par" in env.hands["scientist"]
    assert "par" not in env.hands["researcher"]

    # Shuttle flight from Tokyo station back to Atlanta station
    env.step(MOVES.index("move_atl"))
    assert env.pos["researcher"] == "atl"


def test_unseeded_resets_vary():
    env = Pandemic()
    seen_hands = set()
    for _ in range(5):
        env.reset()
        seen_hands.add(
            (
                tuple(env.hands["medic"]),
                tuple(env.hands["scientist"]),
                tuple(env.hands["researcher"]),
            )
        )
    assert len(seen_hands) > 1


def test_lifecycle_guards():
    env = Pandemic()
    with pytest.raises(RuntimeError):
        env.step(0)
    env.reset(seed=0)
    solve(env)
    with pytest.raises(RuntimeError):
        env.step(0)


def test_bench_adapter_with_mocked_model(monkeypatch, tmp_path):
    env_ref = Pandemic()
    env_ref.reset(seed=0)
    plan = solve(env_ref)
    idx = 0

    def fake_ask(model, prompt, image, schema, cache):
        nonlocal idx
        batch = plan[idx : idx + 4]
        idx += len(batch)
        return {
            "proposal": {"actions": batch},
            "input_tokens": 10,
            "output_tokens": 5,
            "cost": 0.0,
            "seconds": 0.01,
            "request_hash": "abc",
        }

    monkeypatch.setattr(extra, "ask", fake_ask)
    score, reason, reply, meta = extra.pandemic("mock:test", tmp_path, seed=0)
    assert score == 1.0
    assert "cured" in reason
    assert reply["input_tokens"] > 0
    assert len(meta["actions"]) > 0
