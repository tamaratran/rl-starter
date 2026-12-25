# Sudoku 1000

A sudoku on a 1000x1000 grid: a million cells, numbers 1 to 1000, each once in every row, column and box. 1000 is not a square number, so a box is 25 rows by 40 columns.

![The whole grid, one pixel per cell, with the rows, columns and two boxes of one round picked out](preview.png)

The grid is too large to show a model: written out it is 3.9 million characters. So the simulator keeps the whole grid, and a round asks for a block of cells in two boxes of one band. The model gets, as text, those two boxes and every row and column through the asked cells, each written once, with the asked cells named and some other numbers blanked.

- **Cells rest on each other:** the asked cells are where a few rows cross a few columns in each box. Several numbers are missing from a cell's row, column and box alike, about 4 to 7 per cell, and nearly all of them are other asked cells' answers.
- **The two boxes share numbers:** the grid is built so the same numbers sit in the asked rows of both boxes. A number missing from a row may belong in either box, and settling one box settles the other.
- **Filling in what is forced gets stuck:** "only one number fits this cell" and "this number fits only one cell of its box" do not finish a round. A number has to be tried and followed until it breaks a rule.
- **One filling follows the rules:** the generator blanks numbers one at a time and keeps a blank only while its search still finds a single filling. The tests check that again with a separate plain search over the text.

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Sudoku1000-v0", cells=18, blanks=10)
puzzle, info = env.reset(seed=0)  # text: two boxes, three rows and six columns
puzzle, reward, done, _, verdict = env.step(
    [998, 935, 35, 995, 436, 303, 532, 779, 7, 762, 630, 475, 303, 436, 995, 7, 779, 532]
)
```

- **Observation:** text. A letter name is a cell to fill, `_` another blank. 44,000 characters for 18 cells, 70,000 for 50.
- **Action:** one whole number from 1 to 1000 per asked cell, in the order named.
- **Score:** the share of cells filled right, in one step, against the hidden grid. `verdict["success"]` needs all of them.
- **Sizes:** `cells` is 2, 8, 18, 32 or 50 (a square of side 1 to 5 in each box); `blanks` is how many more numbers are missing from each row and column, 0 to 25. Rounds of 2 and 8 cells are too small to need a trial.

`worlds.sudoku1000.solver.solve(puzzle)` fills the cells from the text alone, trying numbers where it must.

## How much a round asks

Over the benchmark's 6 seeds at each size, with 10 more blanks per line:

| | 18 cells | 32 cells | 50 cells |
|---|---:|---:|---:|
| Numbers that fit a cell read on its own | 4.3 | 6.1 | 6.6 |
| Cells with one such number, per round | 0 to 2 | 0 to 1 | 0 to 1 |
| Cells right when each takes the smallest number that fits | 35% | 21% | 22% |
| Rounds that need a trial number | 6 of 6 | 6 of 6 | 6 of 6 |
| Trial numbers the solver spends | 2 to 4 | 2 to 202 | 28 to 1174 |

## Results

Three models, through Codex and Claude Code on subscriptions with every tool off, 6 rounds at each size.

| Size | GPT-6.3 Astra | Claude Fable 5.2 | GPT-6.1 Terra |
|---|---:|---:|---:|
| 18 cells, 10 blanks | 6 of 6 rounds | 6 of 6 | 0 of 6 |
| 32 cells, 10 blanks | 5 of 6 (29 of 32 cells in the other) | 6 of 6 | 0 of 6 |
| 50 cells, 10 blanks | 5 of 6 (48 of 50 cells in the other) | 6 of 6 | 0 of 6 |

The top two still solve it, but by working it out: Fable took 3.5 to 11 minutes on a 50-cell round and GPT-6.3 Astra 1 to 3.5. GPT-6.1 Terra answered within 30 seconds every time with an empty list, which scores nothing; in the one call watched it first asked to run code, which is switched off, and then gave up. The rows are in [evals/codex](../../evals/codex/results.md) and [evals/claude-code](../../evals/claude-code/results.md).

An earlier version asked for cells that each had one number missing from its row, column and box, so no cell depended on another; both top models filled every cell of it and Terra 8 of 18 rounds. `python -m worlds.sudoku1000.film` films a saved round: it flies from the whole grid into each asked cell and shows the number sent.
