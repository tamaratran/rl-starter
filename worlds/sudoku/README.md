# Whim/Sudoku-v0

A complicated **9×9 Variant Sudoku** environment that layers four visual constraint families on top of classic Sudoku:

1. **Classic 9×9 Sudoku** — digits `1`–`9` appear once in every row, column, and 3×3 box.
2. **Anti-Knight** — equal digits cannot be separated by a chess knight's move (`±1, ±2` or `±2, ±1`).
3. **Killer Cages** — dashed blue cages (with subtle pastel tints) whose digits are distinct and sum to the target number in the top-left corner.
4. **Thermometers** — gray paths where digits strictly increase from the circular bulb to the tip.
5. **Kropki Dots** — white dots mark consecutive adjacent digits (`|a - b| = 1`); black dots mark a 2:1 ratio (`a = 2b` or `b = 2a`).

Each seeded puzzle is generated from a random Anti-Knight solution and pruned down to **15 given digits** (below the 17-given minimum for classic Sudoku), verified by an exact constraint solver to have **exactly one solution** under all five rules and multiple solutions under classic Sudoku rules alone.

## Spaces

- **Observation**: RGB image (`760 × 1020 × 3`, `uint8`) showing the 9×9 grid with `R1`–`R9` / `C1`–`C9` coordinates, givens, cages, thermometers, Kropki dots, and rules legend.
- **Action**: `MultiDiscrete([9] * 81)` — row-major grid of 81 values `0..8` representing digits `1..9`.
- **Reward**: `1.0` if every rule is satisfied, `0.0` otherwise (single-step episode).

## Benchmark

```sh
uv run --extra bench python -m worlds.bench <provider:model> --env sudoku
```
