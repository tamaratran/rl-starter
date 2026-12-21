"""Fill blank cells of a 1000x1000 sudoku from the row, column and box that cross at each."""

from string import ascii_uppercase
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

SIZE = 1000
TALL, WIDE = 25, 40  # a box is 25 rows by 40 columns, so it holds 1000 cells
BANDS, STACKS = SIZE // TALL, SIZE // WIDE
BLANK, ASKED = "_", "?"
CELLS, BLANKS = 3, 10
MOST = 12  # asked cells; more would leave too few columns free for each row's blanks
FEWEST = 4  # blanks a line needs before every pair of lines can share a wrong number
RULES = (
    f"This is a sudoku on a {SIZE}x{SIZE} grid. Every row, every column and every box holds "
    f"each number from 1 to {SIZE} exactly once. A box is {TALL} rows by {WIDE} columns; the "
    f"boxes tile the grid, so the first covers rows 1-{TALL} and columns 1-{WIDE}. Rows and "
    "columns are numbered from 1. The grid is too large to show, so for each cell you must "
    "fill you are given its whole row, its whole column and its whole box. In those, "
    f"'{ASKED}' is the cell to fill and '{BLANK}' is another blank cell. Each cell to fill "
    "has exactly one number that fits."
)


def solved(rng):
    """A full grid: a shifted pattern with its rows, columns, bands, stacks and numbers shuffled."""
    r, c = np.arange(SIZE)[:, None], np.arange(SIZE)[None, :]
    grid = (WIDE * (r % TALL) + r // TALL + c) % SIZE
    rows = np.concatenate(
        [b * TALL + rng.permutation(TALL) for b in rng.permutation(BANDS)]
    )
    cols = np.concatenate(
        [s * WIDE + rng.permutation(WIDE) for s in rng.permutation(STACKS)]
    )
    return (rng.permutation(SIZE)[grid[rows][:, cols]] + 1).astype(np.int32)


def box(row, col):
    """The slices of rows and columns that make up the box holding a cell."""
    top, left = row // TALL * TALL, col // WIDE * WIDE
    return slice(top, top + TALL), slice(left, left + WIDE)


def dig(rng, grid, cell, blanks, rows, cols):
    """Blank cells in one cell's row, column and box so only all three together give its number.

    Each line loses `blanks` numbers. Every pair of lines shares at least one wrong number,
    so two lines never settle it, and the cell's own number is the only one all three lack.
    `rows` and `cols` are the cells no line here may blank, because another cell's lines cross them.
    """
    row, col = cell
    high, wide = box(row, col)
    answer = int(grid[row, col])
    in_row = {int(v): (row, c) for c, v in enumerate(grid[row]) if cols[c]}
    in_col = {int(v): (r, col) for r, v in enumerate(grid[:, col]) if rows[r]}
    in_box = {
        int(grid[r, c]): (r, c)
        for r in range(high.start, high.stop)
        for c in range(wide.start, wide.stop)
        if r != row and c != col
    }
    shared = (blanks - 1) // 3
    alone = blanks - 1 - 2 * shared
    lines = (in_row, in_col, in_box)
    picked, used = [[], [], []], {answer}

    def take(count, both):
        pool = [v for v in both[0] if all(v in b for b in both[1:]) and v not in used]
        for value in rng.permutation(pool)[:count].tolist():
            used.add(value)
            for line in both:
                picked[lines.index(line)].append(line[value])

    take(shared, (in_row, in_col))
    take(shared, (in_row, in_box))
    take(shared, (in_col, in_box))
    for line in lines:
        take(alone, (line,))
    if any(len(line) != blanks - 1 for line in picked):
        raise RuntimeError("Too few free cells to blank around an asked cell")
    return [cell, *(spot for line in picked for spot in line)]


def write(values):
    return " ".join(str(v) if v > 0 else (ASKED if v < 0 else BLANK) for v in values)


class Sudoku1000(gym.Env):
    """One answer per episode: a number for each asked cell, graded against the hidden grid."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None, cells=CELLS, blanks=BLANKS):
        if not 1 <= cells <= MOST:
            raise ValueError(f"Ask for 1 to {MOST} cells")
        if not FEWEST <= blanks <= TALL:
            raise ValueError(f"Blank {FEWEST} to {TALL} numbers in each line")
        self.render_mode = render_mode
        self.cells, self.blanks = cells, blanks
        self.observation_space = spaces.Text(
            min_length=1,
            max_length=cells * 3 * SIZE * 5 + 10_000,
            charset="".join(map(chr, range(32, 127))) + "\n",
        )
        self.action_space = spaces.MultiDiscrete([SIZE] * cells, start=[1] * cells)
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.grid = solved(rng)
        bands = rng.permutation(BANDS)[: self.cells]
        stacks = rng.permutation(STACKS)[: self.cells]
        self.asked = [
            (int(b * TALL + rng.integers(TALL)), int(s * WIDE + rng.integers(WIDE)))
            for b, s in zip(bands, stacks, strict=True)
        ]
        rows, cols = np.ones(SIZE, bool), np.ones(SIZE, bool)
        for row, col in self.asked:
            high, wide = box(row, col)
            rows[high], cols[wide] = False, False
        self.shown = self.grid.copy()
        for cell in self.asked:
            for spot in dig(rng, self.grid, cell, self.blanks, rows, cols):
                self.shown[spot] = 0
        self.puzzle = self.text()
        self.answers = [int(self.grid[cell]) for cell in self.asked]
        self.verdict = None
        info = {
            "statement": RULES,
            "cells": self.cells,
            "names": list(ascii_uppercase[: self.cells]),
            "characters": len(self.puzzle),
        }
        return self.puzzle, info

    def text(self):
        parts = []
        for name, (row, col) in zip(ascii_uppercase, self.asked, strict=False):
            high, wide = box(row, col)
            view = self.shown.copy()
            view[row, col] = -1
            where = f"rows {high.start + 1}-{high.stop}, columns {wide.start + 1}-{wide.stop}"
            parts += [
                f"Cell {name} is at row {row + 1}, column {col + 1}, in the box of {where}.",
                f"Row {row + 1}, columns 1 to {SIZE}:",
                write(view[row]),
                f"Column {col + 1}, rows 1 to {SIZE}:",
                write(view[:, col]),
                f"The box of {where}, one line per row:",
                *(write(line) for line in view[high, wide]),
                "",
            ]
        return "\n".join(parts)

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("The answer has already been submitted")
        action = np.asarray(action)
        if (
            action.shape != (self.cells,)
            or not np.issubdtype(action.dtype, np.integer)
            or not self.action_space.contains(action.astype(np.int64))
        ):
            raise ValueError(f"Submit {self.cells} whole numbers from 1 to {SIZE}")
        right = [int(a) == b for a, b in zip(action, self.answers, strict=True)]
        self.submitted = [int(a) for a in action]
        self.verdict = {
            "success": all(right),
            "reason": "filled every cell" if all(right) else "filled a cell wrongly",
            "right": sum(right),
            "cells": self.cells,
        }
        return self.puzzle, sum(right) / self.cells, True, False, dict(self.verdict)

    def render(self):
        """One pixel per cell, shaded by its number, with each asked cell's lines picked out."""
        shade = (60 + self.grid * 150 // SIZE).astype(np.uint8)
        image = np.repeat(shade[..., None], 3, axis=2)
        for row, col in self.asked:
            high, wide = box(row, col)
            for part in ((row, slice(None)), (slice(None), col), (high, wide)):
                image[part] = np.clip(
                    image[part] * (0.5, 0.75, 1.0) + (10, 40, 45), 0, 255
                )
        for row, col in zip(*np.nonzero(self.shown == 0), strict=True):
            image[max(row - 1, 0) : row + 2, max(col - 1, 0) : col + 2] = (240, 140, 40)
        for row, col in self.asked:
            image[max(row - 3, 0) : row + 4, max(col - 3, 0) : col + 4] = (220, 60, 50)
        return image
