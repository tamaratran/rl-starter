# Sudoku 1000

A sudoku on a 1000x1000 grid: a million cells, numbers 1 to 1000, each once in every row, column and box. 1000 is not a square number, so a box is 25 rows by 40 columns.

![The whole grid, one pixel per cell, with the lines through three asked cells](preview.png)

The grid is too large to show a model: written out it is 3.9 million characters. So the simulator keeps the whole grid, and a round asks for a few cells. For each one the model gets, as text, the cell's whole row, whole column and whole box, with some numbers blanked.

- **One answer fits:** the cell's number is the only one missing from all three lines.
- **All three lines are needed:** each line is missing several numbers, and every pair of lines shares at least one wrong number.
- **Asked cells do not help each other:** they sit in different rows, columns and boxes, and no blank lies where two cells' lines cross.

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Sudoku1000-v0", cells=3, blanks=10)
puzzle, info = env.reset(seed=0)  # text: three cells, each with its row, column and box
puzzle, reward, done, _, verdict = env.step([595, 483, 745])
```

- **Observation:** text. `?` is the cell to fill, `_` another blank. About 12,000 characters per asked cell.
- **Action:** one whole number from 1 to 1000 per asked cell, in order.
- **Score:** the share of cells filled right, in one step. `verdict["success"]` needs all of them.
- **Sizes:** `cells` from 1 to 12, `blanks` (numbers missing from each line) from 4 to 25.

`worlds.sudoku1000.solver.solve(puzzle)` fills the cells from the text alone.

## What a careless reader scores

Share of cells right over 10 seeds, taking the smallest number that fits the lines read:

| Lines read | 1 cell, 4 blanks | 3 cells, 10 blanks | 6 cells, 25 blanks |
|---|---:|---:|---:|
| Row only | 40% | 13% | 2% |
| Row and column | 60% | 33% | 8% |
| Row, column and box | 100% | 100% | 100% |

This tests careful bookkeeping over three lists of 1000 numbers more than sudoku deduction: no cell depends on first working out another. The benchmark plays 6 rounds at each of the three sizes above.

## Results

Six models, through Claude Code and Codex on subscriptions with every tool off. Each figure is the mean share of cells right over 6 rounds.

| Size | GPT-6.3 Astra | GPT-6 Astra | Fable 5.2 | Opus 5.5 | Sonnet 5.5 | Haiku 5.5 |
|---|---:|---:|---:|---:|---:|---:|
| 1 cell, 4 blanks | 100% | 100% | 100% | 100% | 67% | 0% |
| 3 cells, 10 blanks | 100% | 100% | 100% | 100% | 72% | 0% |
| 6 cells, 25 blanks | 100% | 100% | 100% | 67% | 22% | 0% |

It is solved at the top: both Astras and Fable 5.2 filled every cell at every size. Opus 5.5's two lost rounds at the largest size are calls that timed out at the harness's 900 seconds, not wrong answers. Haiku 5.5 got no cell right. The rows are in [evals/codex](../../evals/codex/results.md) and [evals/claude-code](../../evals/claude-code/results.md). `python -m worlds.sudoku1000.film` films a saved round: it flies from the whole grid into each asked cell and shows the number sent.
