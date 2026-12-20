"""Tests for Whim/Sudoku-v0 (Variant Sudoku) and its benchmark adapter."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.sudoku import Sudoku, solve
from worlds.sudoku.solver import (
    KNIGHT_PEERS,
    Arrow,
    Cage,
    KropkiDot,
    VariantPuzzle,
    grade_grid,
    solve_variant,
)


def test_reference_solver_clears_all_benchmark_seeds():
    env = gym.make("Whim/Sudoku-v0").unwrapped
    for seed in range(6):
        obs, info = env.reset(seed=seed)
        assert env.observation_space.contains(obs)
        assert info["givens"] <= 8
        assert info["cages"] >= 4
        assert info["thermos"] >= 2
        assert info["kropki"] >= 4
        assert info["whispers"] >= 2
        assert info["arrows"] >= 2

        action = solve(env)
        obs2, reward, terminated, truncated, step_info = env.step(action)
        assert env.observation_space.contains(obs2)
        assert reward == 1.0
        assert terminated is True
        assert truncated is False
        assert step_info["success"] is True


def test_generated_puzzles_are_unique_only_with_variant_rules():
    env = Sudoku()
    for seed in range(6):
        env.reset(seed=seed)
        p = env.puzzle
        assert p is not None
        # Exactly one solution under full variant constraints
        var_sols = solve_variant(
            p.givens, p.cages, p.thermos, p.kropki, p.whispers, p.arrows, limit=2
        )
        assert len(var_sols) == 1
        assert var_sols[0] == p.solution
        # Under-constrained under classic 9x9 rules alone
        classic_sols = solve_variant(
            p.givens, (), (), (), limit=2, anti_knight=False, max_nodes=5_000
        )
        assert len(classic_sols) == 2


def test_grade_grid_catches_every_constraint_violation():
    env = Sudoku()
    env.reset(seed=0)
    p = env.puzzle
    assert p is not None
    sol = list(p.solution)

    # 1. Valid solution passes
    ok, _ = grade_grid(sol, p)
    assert ok is True

    # 2. Given mismatch fails
    g_idx = next(i for i, v in enumerate(p.givens) if v != 0)
    bad_given = list(sol)
    bad_given[g_idx] = (bad_given[g_idx] % 9) + 1
    ok, reason = grade_grid(bad_given, p)
    assert not ok and "given" in reason

    # 3. Row duplicate fails (using synthetic puzzle with no givens)
    bare = VariantPuzzle(solution=p.solution, givens=(0,) * 81, cages=(), thermos=(), kropki=())
    bad_row = list(sol)
    bad_row[0] = bad_row[1]
    ok, reason = grade_grid(bad_row, bare)
    assert not ok and "row" in reason

    # 4. Anti-Knight violation fails on an otherwise valid classic Sudoku grid
    # Build a valid classic Sudoku that violates Anti-Knight (swap two bands/rows)
    classic_only = []
    for r in range(9):
        for c in range(9):
            classic_only.append((r * 3 + r // 3 + c) % 9 + 1)
    # Swap row 0 and row 1 within band 0 -> still valid classic Sudoku, creates knight clash
    swapped = list(classic_only)
    swapped[0:9], swapped[9:18] = swapped[9:18], swapped[0:9]
    has_knight_clash = any(
        swapped[i] == swapped[j] for i in range(81) for j in KNIGHT_PEERS[i]
    )
    assert has_knight_clash
    ok, reason = grade_grid(swapped, bare)
    assert not ok and "anti-knight" in reason

    # 5. Killer cage sum violation fails
    wrong_cage = VariantPuzzle(
        solution=p.solution,
        givens=(0,) * 81,
        cages=(Cage(cells=(0, 1), total=sol[0] + sol[1] + 1),),
        thermos=(),
        kropki=(),
    )
    ok, reason = grade_grid(sol, wrong_cage)
    assert not ok and "killer cage" in reason

    # 6. Thermometer violation fails (reversed order)
    t_pair = (0, 1) if sol[0] > sol[1] else (1, 0)
    wrong_thermo = VariantPuzzle(
        solution=p.solution,
        givens=(0,) * 81,
        cages=(),
        thermos=(t_pair,),
        kropki=(),
    )
    ok, reason = grade_grid(sol, wrong_thermo)
    assert not ok and "thermometer" in reason

    # 7. Kropki violation fails
    # Find an adjacent pair that is NOT consecutive
    non_consec = next(
        (i, i + 1) for i in range(80) if i % 9 != 8 and abs(sol[i] - sol[i + 1]) != 1
    )
    wrong_kropki = VariantPuzzle(
        solution=p.solution,
        givens=(0,) * 81,
        cages=(),
        thermos=(),
        kropki=(KropkiDot(non_consec[0], non_consec[1], "white"),),
    )
    ok, reason = grade_grid(sol, wrong_kropki)
    assert not ok and "white kropki" in reason

    # 8. German Whisper violation fails
    close_pair = next(
        (i, i + 1) for i in range(80) if i % 9 != 8 and abs(sol[i] - sol[i + 1]) < 5
    )
    wrong_whisper = VariantPuzzle(
        solution=p.solution,
        givens=(0,) * 81,
        cages=(),
        thermos=(),
        kropki=(),
        whispers=(close_pair,),
    )
    ok, reason = grade_grid(sol, wrong_whisper)
    assert not ok and "german whisper" in reason

    # 9. Arrow sum violation fails
    wrong_arrow = VariantPuzzle(
        solution=p.solution,
        givens=(0,) * 81,
        cages=(),
        thermos=(),
        kropki=(),
        arrows=(Arrow(circle=0, shaft=(1, 2)),)
        if sol[0] != sol[1] + sol[2]
        else (Arrow(circle=0, shaft=(1, 9)),),
    )
    ok, reason = grade_grid(sol, wrong_arrow)
    assert not ok and "arrow" in reason


def test_sparse_target_still_guarantees_unique_solution():
    env = Sudoku(target_givens=4)
    env.reset(seed=189)
    p = env.puzzle
    assert p is not None
    sols = solve_variant(
        p.givens, p.cages, p.thermos, p.kropki, p.whispers, p.arrows, limit=2, max_nodes=200_000
    )
    assert len(sols) == 1
    assert sols[0] == p.solution


def test_whisper_fallback_populates_hard_seed():
    env = Sudoku()
    _, info = env.reset(seed=2110)
    assert info["whispers"] >= 1
    assert info["arrows"] >= 1


def test_unseeded_resets_vary():
    env = Sudoku()
    env.reset()
    first = env.puzzle.solution
    env.reset()
    second = env.puzzle.solution
    assert first != second


def test_lifecycle_guards():
    env = Sudoku()
    with pytest.raises(RuntimeError):
        env.step(np.zeros(81, dtype=np.int64))
    env.reset(seed=0)
    env.step(solve(env))
    with pytest.raises(RuntimeError):
        env.step(np.zeros(81, dtype=np.int64))


def test_bench_adapter_valid_and_invalid(monkeypatch, tmp_path):
    env = Sudoku()
    env.reset(seed=0)
    assert env.puzzle is not None
    good_rows = [
        "".join(str(env.puzzle.solution[r * 9 + c]) for c in range(9)) for r in range(9)
    ]

    def fake_ask_good(model, prompt, image, schema, cache):
        return {
            "proposal": {"rows": good_rows},
            "request_hash": "abc",
            "input_tokens": 100,
            "output_tokens": 50,
            "cost": 0.0,
            "seconds": 0.1,
        }

    monkeypatch.setattr(extra, "ask", fake_ask_good)
    score, reason, _, _ = extra.sudoku("fake:model", tmp_path, seed=0)
    assert score == 1.0
    assert "solved" in reason

    def fake_ask_bad(model, prompt, image, schema, cache):
        return {
            "proposal": {"rows": ["123"]},
            "request_hash": "def",
            "input_tokens": 10,
            "output_tokens": 5,
            "cost": 0.0,
            "seconds": 0.1,
        }

    monkeypatch.setattr(extra, "ask", fake_ask_bad)
    score, reason, _, _ = extra.sudoku("fake:model", tmp_path, seed=0)
    assert score == 0.0
    assert "invalid grid format" in reason
