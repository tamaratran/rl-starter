"""Fill blank cells in two boxes of a 1000x1000 sudoku that only come out together, some by trial."""

from itertools import product
from string import ascii_uppercase
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

SIZE = 1000
TALL, WIDE = 25, 40  # a box is 25 rows by 40 columns, so it holds 1000 cells
BANDS, STACKS = SIZE // TALL, SIZE // WIDE
BLANK = "_"
CELLS, BLANKS = 32, 10
SIDES = range(1, 6)  # the asked cells are a square of this side in each of two boxes
DEALS = 4  # rounds dealt; the one that takes the most trial numbers is played
TRIES = 400  # trial numbers the generator will spend on showing a round has one filling
NAMES = [*ascii_uppercase, *(a + b for a, b in product(ascii_uppercase, repeat=2))]
RULES = (
    f"This is a sudoku on a {SIZE}x{SIZE} grid. Every row, every column and every box holds "
    f"each number from 1 to {SIZE} exactly once. A box is {TALL} rows by {WIDE} columns; the "
    f"boxes tile the grid, so the first covers rows 1-{TALL} and columns 1-{WIDE}. Rows and "
    "columns are numbered from 1. The grid is too large to show, so you are given only the "
    "two boxes that hold the cells you must fill, and the rows and columns through those "
    f"cells, each written once. In those, a letter name is a cell to fill and '{BLANK}' is "
    "another blank cell you need not fill. For most cells several numbers are missing from "
    "its row, column and box alike, so the cells have to be worked out from each other, and "
    "you may have to try a number and follow it until it breaks a rule. Exactly one way of "
    "filling them all follows the rules."
)


def fillings(fits, rows, boxes, most=2, guess=True, tried=None, budget=None):
    """Up to `most` ways to give each cell one of its numbers, as dicts from cell to number.

    `rows` and `boxes` are lists of cells that may not repeat a number, and each box must
    also use every number its cells could hold. A cell left with one number takes it, and a
    number left with one cell in its box goes there. When neither applies and `guess` is
    set, a cell is tried with each of its numbers in turn; `tried` collects those tries, and
    past `budget` of them the search gives up and returns None.
    """
    tried = [] if tried is None else tried
    near = {cell: set() for cell in fits}
    for group in (*rows, *boxes):
        for cell in group:
            near[cell].update(group)
    found = []

    def settle(left, done):
        todo = [cell for cell in left if cell not in done and len(left[cell]) == 1]
        while True:
            while todo:
                cell = todo.pop()
                if cell in done:
                    continue
                if len(left[cell]) != 1:
                    return False
                (number,) = left[cell]
                done[cell] = number
                for other in near[cell]:
                    if other != cell and number in left[other]:
                        left[other].discard(number)
                        if not left[other]:
                            return False
                        if len(left[other]) == 1:
                            todo.append(other)
            for group in boxes:
                homes = {}
                for cell in group:
                    for number in left[cell]:
                        homes.setdefault(number, []).append(cell)
                if len(homes) < len(group):
                    return False
                for number, cells in homes.items():
                    if len(cells) == 1 and cells[0] not in done:
                        left[cells[0]] = {number}
                        todo.append(cells[0])
            if not todo:
                return True

    def go(left, done):
        if (
            len(found) >= most
            or (budget is not None and len(tried) > budget)
            or not settle(left, done)
        ):
            return
        open_ = [cell for cell in left if cell not in done]
        if not open_:
            found.append(dict(done))
            return
        if not guess:
            return
        cell = min(open_, key=lambda c: (len(left[c]), c))
        for number in sorted(left[cell]):
            tried.append(cell)
            trial = {c: set(numbers) for c, numbers in left.items()}
            trial[cell] = {number}
            go(trial, dict(done))

    go({cell: set(numbers) for cell, numbers in fits.items()}, {})
    return None if budget is not None and len(tried) > budget else found


def deal(rng):
    """A full grid, and a band and two stacks in it where rows of the two boxes share numbers.

    A number is a pair. Its first half comes from a 25x25 Latin square, one per band, read by
    row within the band and stack. Its second half comes from a 40x40 Latin square, one per
    stack and first half, read by band and column within the stack. Every square is a
    shuffled addition table of its own. In the band returned, the second box's squares are
    turned so that each row of numbers in the first box is also a row in the second.
    """

    def tables(count, side):
        mixes = np.stack([rng.permutation(side) for _ in range(3 * count)])
        return mixes.reshape(3, count, side)

    row, stack, half = tables(BANDS, TALL)
    band, col, other = (t.reshape(STACKS, TALL, WIDE) for t in tables(STACKS * TALL, WIDE))
    b0 = int(rng.integers(BANDS))
    s0, s1 = (int(s) for s in rng.permutation(STACKS)[:2])
    turn = rng.permutation(WIDE)  # column of the first box -> column of the second
    for x in range(TALL):
        first = other[s0, x][(band[s0, x, b0] + col[s0, x]) % WIDE]
        other[s1, x][(band[s1, x, b0] + col[s1, x, turn]) % WIDE] = first
    b, a, s, c = np.ogrid[:BANDS, :TALL, :STACKS, :WIDE]
    x = half[b, (row[b, a] + stack[b, s]) % TALL]
    y = other[s, x, (band[s, x, b] + col[s, x, c]) % WIDE]
    grid = rng.permutation(SIZE)[x * WIDE + y] + 1
    step = (stack[b0, s1] - stack[b0, s0]) % TALL
    start = int(rng.integers(TALL))
    rows = np.argsort(row[b0])[(start + step * np.arange(TALL)) % TALL]  # each shares with the next
    plan = {"band": b0, "stacks": (s0, s1), "rows": rows.tolist(), "turn": turn.tolist()}
    return grid.reshape(SIZE, SIZE).astype(np.int32), plan


def solved(rng):
    return deal(rng)[0]


def box(row, col):
    """The slices of rows and columns that make up the box holding a cell."""
    top, left = row // TALL * TALL, col // WIDE * WIDE
    return slice(top, top + TALL), slice(left, left + WIDE)


def write(values, names):
    return " ".join(names.get(i, BLANK) if v == 0 else str(v) for i, v in enumerate(values))


class Sudoku1000(gym.Env):
    """One answer per episode: a number for each asked cell, graded against the hidden grid."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None, cells=CELLS, blanks=BLANKS):
        self.side = next((n for n in SIDES if 2 * n * n == cells), None)
        if self.side is None:
            raise ValueError(f"Ask for {', '.join(str(2 * n * n) for n in SIDES)} cells")
        if not 0 <= blanks <= TALL:
            raise ValueError(f"Blank 0 to {TALL} more numbers in each line")
        self.render_mode = render_mode
        self.cells, self.blanks = cells, blanks
        self.observation_space = spaces.Text(
            min_length=1,
            max_length=17 * SIZE * 5 + 10_000,
            charset="".join(map(chr, range(32, 127))) + "\n",
        )
        self.action_space = spaces.MultiDiscrete([SIZE] * cells, start=[1] * cells)
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.grid, plan = grid, _ = deal(rng)
        side = self.side
        top, lefts = plan["band"] * TALL, [s * WIDE for s in plan["stacks"]]
        self.rows = sorted(top + a for a in plan["rows"][:side])
        within = rng.permutation(WIDE)[:side].tolist()
        self.cols = sorted(
            [lefts[0] + c for c in within] + [lefts[1] + plan["turn"][c] for c in within]
        )
        self.asked = [(r, c) for r in self.rows for c in self.cols]
        value = {cell: int(grid[cell]) for cell in self.asked}
        self.boxes = [[cell for cell in self.asked if cell[1] // WIDE * WIDE == left] for left in lefts]
        self.lines = [[cell for cell in self.asked if cell[0] == r] for r in self.rows]
        held = [{value[cell] for cell in group} for group in self.boxes]
        inside = held[0] | held[1]

        def spot(line, number):
            """Where a line holds a number, or None if blanking it there would open a box."""
            kind, at = line
            place = int(np.nonzero((grid[at] if kind == "row" else grid[:, at]) == number)[0][0])
            cell = (at, place) if kind == "row" else (place, at)
            boxed = cell[0] // TALL * TALL == top and cell[1] // WIDE * WIDE in lefts
            return None if boxed and cell not in value else cell

        # Every line starts out missing only its own cells' numbers, so each cell has one.
        # Take more of the boxes' numbers out of the lines, one at a time, for as long as
        # the cells still have only one filling between them.
        def dealt():
            lacks = {("row", r): {value[r, c] for c in self.cols} for r in self.rows}
            lacks |= {("col", c): {value[r, c] for r in self.rows} for c in self.cols}

            def fits():
                return {
                    (r, c): lacks["row", r] & lacks["col", c] & held[(r, c) in self.boxes[1]]
                    for r, c in self.asked
                }

            def one(tried):
                found = fillings(fits(), self.lines, self.boxes, 2, True, tried, TRIES)
                return found is not None and len(found) == 1

            spare = [
                (line, n)
                for line in lacks
                for n in sorted(inside - lacks[line])
                if spot(line, n) is not None
            ]
            for pick in rng.permutation(len(spare)):
                line, number = spare[pick]
                lacks[line].add(number)
                if not one([]):
                    lacks[line].remove(number)
            tried = []
            assert one(tried)
            return len(tried), fits(), lacks

        deals = [dealt() for _ in range(DEALS)]
        while side > 2 and not max(d[0] for d in deals) and len(deals) < 5 * DEALS:
            deals.append(dealt())  # plain filling-in finished every one so far
        self.tries, self.fits, self.lacks = max(deals, key=lambda deal: deal[0])
        lacks = self.lacks

        self.shown = grid.copy()
        for (kind, at), numbers in lacks.items():
            line = grid[at] if kind == "row" else grid[:, at]
            keep = np.ones(SIZE, bool)
            for start, wide in ((top, TALL),) if kind == "col" else [(left, WIDE) for left in lefts]:
                keep[start : start + wide] = False  # the extra blanks stay outside the boxes
            other = [int(n) for n in rng.permutation(line[keep]) if int(n) not in inside]
            for number in [*sorted(numbers), *other[: self.blanks]]:
                self.shown[spot((kind, at), number)] = 0
        self.names = dict(zip(self.asked, NAMES, strict=False))
        self.puzzle = self.text()
        self.answers = [value[cell] for cell in self.asked]
        self.verdict = None
        info = {
            "statement": RULES,
            "cells": self.cells,
            "names": NAMES[: self.cells],
            "characters": len(self.puzzle),
        }
        return self.puzzle, info

    def text(self):
        named = self.names
        parts = ["The cells to fill:"]
        for (row, col), name in named.items():
            high, wide = box(row, col)
            parts.append(
                f"Cell {name} is at row {row + 1}, column {col + 1}, in the box of rows "
                f"{high.start + 1}-{high.stop}, columns {wide.start + 1}-{wide.stop}."
            )
        for row in self.rows:
            marks = {c: n for (r, c), n in named.items() if r == row}
            parts += ["", f"Row {row + 1}, columns 1 to {SIZE}:", write(self.shown[row], marks)]
        for col in self.cols:
            marks = {r: n for (r, c), n in named.items() if c == col}
            parts += ["", f"Column {col + 1}, rows 1 to {SIZE}:", write(self.shown[:, col], marks)]
        for group in self.boxes:
            high, wide = box(*group[0])
            parts += [
                "",
                (
                    f"The box of rows {high.start + 1}-{high.stop}, columns {wide.start + 1}-"
                    f"{wide.stop}, one line per row:"
                ),
                *(
                    write(
                        self.shown[r, wide],
                        {c - wide.start: named[at, c] for at, c in group if at == r},
                    )
                    for r in range(high.start, high.stop)
                ),
            ]
        return "\n".join(parts) + "\n"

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
