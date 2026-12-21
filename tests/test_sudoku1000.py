"""The grid is a real 1000x1000 sudoku and each asked cell has one number that fits."""

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.sudoku1000 import ASKED, BLANK, SIZE, TALL, WIDE, Sudoku1000, box, solved
from worlds.sudoku1000.solver import lines, solve

EVERY = set(range(1, SIZE + 1))


def test_the_hidden_grid_holds_every_number_once_in_each_row_column_and_box():
    grid = solved(np.random.default_rng(3))
    assert grid.shape == (SIZE, SIZE)
    assert all(set(row) == EVERY for row in grid)
    assert all(set(col) == EVERY for col in grid.T)
    for top in range(0, SIZE, TALL):
        for left in range(0, SIZE, WIDE):
            assert set(grid[top : top + TALL, left : left + WIDE].ravel()) == EVERY


@pytest.mark.parametrize(("cells", "blanks"), [(1, 4), (3, 10), (6, 25), (12, 25)])
def test_each_asked_cell_needs_all_three_lines_and_then_has_one_answer(cells, blanks):
    for seed in range(4):
        env = gym.make("Whim/Sudoku1000-v0", cells=cells, blanks=blanks).unwrapped
        puzzle, info = env.reset(seed=seed)
        assert env.observation_space.contains(puzzle) and info["characters"] == len(
            puzzle
        )
        assert puzzle.count(ASKED) == 3 * cells
        assert puzzle.count(BLANK) == 3 * cells * (blanks - 1)
        for (row, col, held), answer in zip(lines(puzzle), env.answers, strict=True):
            lacks = [EVERY - set(part) for part in (row, col, held)]
            assert [len(lack) for lack in lacks] == [blanks] * 3
            assert lacks[0] & lacks[1] & lacks[2] == {answer}
            for one, other in ((0, 1), (0, 2), (1, 2)):
                assert len(lacks[one] & lacks[other]) > 1
        _, reward, done, _, verdict = env.step(solve(puzzle))
        assert (reward, done, verdict["success"]) == (1.0, True, True)


def test_the_text_is_the_hidden_grid_with_only_the_blanks_removed():
    env = Sudoku1000(cells=2, blanks=7)
    puzzle, _ = env.reset(seed=5)
    for (row, col), (in_row, in_col, in_box) in zip(
        env.asked, lines(puzzle), strict=True
    ):
        assert f"row {row + 1}, column {col + 1}," in puzzle
        assert set(in_row) < set(env.grid[row]) and set(in_col) < set(env.grid[:, col])
        assert set(in_box) < set(env.grid[box(row, col)].ravel())
    assert (env.shown == 0).sum() == 2 * (3 * 6 + 1)
    assert ((env.shown == env.grid) | (env.shown == 0)).all()


def test_same_seed_same_round_and_a_new_seed_a_new_one():
    one, two, other = (Sudoku1000().reset(seed=s)[0] for s in (1, 1, 2))
    assert one == two != other


def test_reading_fewer_lines_usually_gives_the_wrong_number():
    for use, most in ((1, 0.3), (2, 0.6)):
        right = []
        for seed in range(12):
            env = Sudoku1000(cells=3, blanks=10)
            puzzle, _ = env.reset(seed=seed)
            right.append(env.step(solve(puzzle, use))[1])
        assert np.mean(right) < most


def test_score_is_the_share_of_cells_right_and_one_answer_is_taken():
    env = Sudoku1000(cells=3, blanks=10)
    puzzle, _ = env.reset(seed=0)
    answer = solve(puzzle)
    answer[1] = answer[1] % SIZE + 1
    _, reward, done, _, verdict = env.step(answer)
    assert reward == pytest.approx(2 / 3) and done and not verdict["success"]
    assert verdict["right"] == 2 and verdict["reason"] == "filled a cell wrongly"
    with pytest.raises(RuntimeError):
        env.step(answer)
    assert env.render().shape == (SIZE, SIZE, 3)


def test_bad_answers_and_sizes_are_refused():
    env = Sudoku1000(cells=3, blanks=10)
    env.reset(seed=0)
    for answer in ([1, 2], [0, 1, 2], [1, 2, SIZE + 1], [1.5, 2, 3]):
        with pytest.raises(ValueError):
            env.step(answer)
    for sizes in ({"cells": 0}, {"cells": 13}, {"blanks": 3}, {"blanks": 26}):
        with pytest.raises(ValueError):
            Sudoku1000(**sizes)
