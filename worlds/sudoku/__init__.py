"""Whim/Sudoku-v0: Complicated 9x9 Variant Sudoku environment.

Combines standard 9x9 Sudoku with Anti-Knight, Killer Cages, Thermometers, and
Kropki Dots (white = consecutive, black = 2:1). With only ~15 given digits, the
puzzle is under-constrained under classic rules alone and has a unique solution
only when all four visual variant constraints are respected.
"""

from __future__ import annotations

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from worlds.sudoku.render import HEIGHT, WIDTH, render_sudoku
from worlds.sudoku.solver import (
    VariantPuzzle,
    generate_puzzle,
    grade_grid,
    solve_variant,
)

TARGET_GIVENS = 3


class Sudoku(gym.Env):
    """Single-step visual 9x9 Variant Sudoku environment."""

    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": ["rgb_array"]}

    def __init__(self, render_mode: str = "rgb_array", target_givens: int = TARGET_GIVENS):
        super().__init__()
        self.render_mode = render_mode
        self.target_givens = target_givens
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), np.uint8)
        # 81 cells, each 0..8 representing digits 1..9
        self.action_space = spaces.MultiDiscrete([9] * 81)
        self._ready = False
        self.done = False
        self.puzzle: VariantPuzzle | None = None
        self.submitted: tuple[int, ...] | None = None
        self.status = ""

    def _frame(self) -> np.ndarray:
        assert self.puzzle is not None
        return render_sudoku(self.puzzle, submitted=self.submitted, status=self.status)

    def render(self) -> np.ndarray:
        return self._frame()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._ready = True
        self.done = False
        self.submitted = None
        self.status = ""
        self.puzzle = generate_puzzle(self.np_random, target_givens=self.target_givens)
        return self._frame(), {
            "givens": sum(1 for v in self.puzzle.givens if v != 0),
            "cages": len(self.puzzle.cages),
            "thermos": len(self.puzzle.thermos),
            "kropki": len(self.puzzle.kropki),
            "whispers": len(self.puzzle.whispers),
            "arrows": len(self.puzzle.arrows),
            "success": False,
            "reason": "",
        }

    def step(self, action):
        if not self._ready or self.puzzle is None:
            raise RuntimeError("Call reset() before step().")
        if self.done:
            raise RuntimeError("Episode has ended; call reset().")
        arr = np.asarray(action, dtype=np.int64).reshape(-1)
        if not self.action_space.contains(arr):
            raise ValueError(f"Invalid action shape/values: {action!r}")

        digits = tuple(int(v) + 1 for v in arr)
        self.submitted = digits
        ok, reason = grade_grid(digits, self.puzzle)
        self.status = "SOLVED!" if ok else "INVALID"
        self.done = True
        return (
            self._frame(),
            1.0 if ok else 0.0,
            True,
            False,
            {
                "success": ok,
                "reason": reason,
            },
        )


def solve(env: Sudoku) -> np.ndarray:
    """Solve the current Variant Sudoku puzzle using the constraint solver."""
    if env.puzzle is None:
        raise RuntimeError("Call reset() before solve().")
    sols = solve_variant(
        env.puzzle.givens,
        env.puzzle.cages,
        env.puzzle.thermos,
        env.puzzle.kropki,
        env.puzzle.whispers,
        env.puzzle.arrows,
        limit=1,
    )
    if not sols:
        raise RuntimeError("No solution found for puzzle")
    return np.array([d - 1 for d in sols[0]], dtype=np.int64)
