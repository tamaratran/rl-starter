"""The grid is a real 1000x1000 sudoku whose asked cells have one filling, found only together."""

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.sudoku1000 import SIZE, TALL, WIDE, Sudoku1000, box, fillings, solved
from worlds.sudoku1000.solver import cells, fits, lines, solve

EVERY = set(range(1, SIZE + 1))


def test_the_hidden_grid_holds_every_number_once_in_each_row_column_and_box():
    grid = solved(np.random.default_rng(3))
    assert grid.shape == (SIZE, SIZE)
    assert all(set(row) == EVERY for row in grid)
    assert all(set(col) == EVERY for col in grid.T)
    for top in range(0, SIZE, TALL):
        for left in range(0, SIZE, WIDE):
            assert set(grid[top : top + TALL, left : left + WIDE].ravel()) == EVERY


def every_filling(puzzle):
    """Every way to fill the asked cells that the text allows, by plain search over the text.

    This does not use the generator's or the solver's search: a cell may hold any number
    missing from its row, column and box, cells in one row, column or box must differ, and
    the cells of a box must use up the numbers missing from it.
    """
    left, where = fits(puzzle), cells(puzzle)
    names = sorted(left, key=lambda name: len(left[name]))
    clash = {
        a: {b for b in names if b != a and any(x == y for x, y in zip(where[a], where[b]))}
        for a in names
    }
    found, filled = [], {}

    def go(k):
        if k == len(names):
            found.append([filled[name] for name in left])
            return
        for number in sorted(left[names[k]]):
            if all(filled.get(other) != number for other in clash[names[k]]):
                filled[names[k]] = number
                go(k + 1)
                del filled[names[k]]

    go(0)
    return found


@pytest.mark.parametrize(("count", "blanks"), [(2, 4), (8, 10), (18, 0), (18, 10)])
def test_only_one_filling_follows_the_rules_and_it_is_the_hidden_grid(count, blanks):
    for seed in range(3):
        env = gym.make("Whim/Sudoku1000-v0", cells=count, blanks=blanks).unwrapped
        puzzle, info = env.reset(seed=seed)
        assert env.observation_space.contains(puzzle)
        assert info["characters"] == len(puzzle)
        left = fits(puzzle)
        assert list(left) == info["names"]
        assert [left[name] for name in left] == [env.fits[cell] for cell in env.asked]
        assert every_filling(puzzle) == [env.answers]
        assert env.answers == [int(env.grid[cell]) for cell in env.asked]
        _, reward, done, _, verdict = env.step(solve(puzzle))
        assert (reward, done, verdict["success"]) == (1.0, True, True)


@pytest.mark.parametrize("count", [18, 32])
def test_cells_rest_on_each_other_and_filling_in_what_is_forced_gets_stuck(count):
    alone, stuck = [], 0
    for seed in range(4):
        env = Sudoku1000(cells=count, blanks=10)
        puzzle, _ = env.reset(seed=seed)
        left = fits(puzzle)
        assert np.mean([len(numbers) for numbers in left.values()]) > 3
        assert sum(len(numbers) == 1 for numbers in left.values()) < count / 4
        tried = []
        assert solve(puzzle, tried=tried) == env.answers and bool(tried) == bool(env.tries)
        if env.tries:
            stuck += 1
            with pytest.raises(ValueError):
                solve(puzzle, guess=False)
        alone.append(env.step(solve(puzzle, alone=True))[1])
    assert stuck >= 3 and np.mean(alone) < 0.5


def test_the_search_counts_fillings_and_gives_up_past_its_budget():
    rows, boxes = [["a", "b"]], [["a", "b"]]
    assert fillings({"a": {1}, "b": {1, 2}}, rows, boxes) == [{"a": 1, "b": 2}]
    assert len(fillings({"a": {1, 2}, "b": {1, 2}}, rows, boxes)) == 2
    assert fillings({"a": {1, 2}, "b": {1, 2}}, rows, boxes, guess=False) == []
    assert fillings({"a": {1}, "b": {1}}, rows, boxes) == []
    assert fillings({"a": {1, 2}, "b": {1, 2}}, rows, boxes, budget=0) is None


def test_the_text_is_the_hidden_grid_with_only_the_blanks_removed():
    env = Sudoku1000(cells=8, blanks=7)
    puzzle, _ = env.reset(seed=5)
    shown = lines(puzzle)
    for (row, col), name in env.names.items():
        in_row, in_col, in_box = shown[name]
        assert f"Cell {name} is at row {row + 1}, column {col + 1}," in puzzle
        assert set(in_row) < set(env.grid[row]) and set(in_col) < set(env.grid[:, col])
        assert set(in_box) < set(env.grid[box(row, col)].ravel())
        assert len(in_box) == SIZE - 4  # a box is missing only its asked cells
    assert puzzle.count("\nRow ") == 2 and puzzle.count("\nColumn ") == 4
    assert puzzle.count("The box of rows") == 2
    assert ((env.shown == env.grid) | (env.shown == 0)).all()
    one, two = ({int(env.grid[cell]) for cell in group} for group in env.boxes)
    assert len(one & two) == 2  # the two boxes share numbers, so their cells can be confused


def test_same_seed_same_round_and_a_new_seed_a_new_one():
    one, two, other = (Sudoku1000(cells=8).reset(seed=s)[0] for s in (1, 1, 2))
    assert one == two != other


def test_score_is_the_share_of_cells_right_and_one_answer_is_taken():
    env = Sudoku1000(cells=8, blanks=10)
    puzzle, _ = env.reset(seed=0)
    answer = solve(puzzle)
    answer[1] = answer[1] % SIZE + 1
    _, reward, done, _, verdict = env.step(answer)
    assert reward == pytest.approx(7 / 8) and done and not verdict["success"]
    assert verdict["right"] == 7 and verdict["reason"] == "filled a cell wrongly"
    with pytest.raises(RuntimeError):
        env.step(answer)
    assert env.render().shape == (SIZE, SIZE, 3)


def test_bad_answers_and_sizes_are_refused():
    env = Sudoku1000(cells=2, blanks=10)
    env.reset(seed=0)
    for answer in ([1], [0, 1], [1, SIZE + 1], [1.5, 2]):
        with pytest.raises(ValueError):
            env.step(answer)
    for sizes in ({"cells": 0}, {"cells": 9}, {"cells": 72}, {"blanks": -1}, {"blanks": 26}):
        with pytest.raises(ValueError):
            Sudoku1000(**sizes)
