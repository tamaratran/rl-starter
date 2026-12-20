# Whim/Sudoku-v0

A Cracking-the-Cryptic-style **9×9 Variant Sudoku** environment that layers six visual constraint families on top of classic Sudoku with only **3–5 given digits**:

1. **Classic 9×9 Sudoku** — digits `1`–`9` appear once in every row, column, and 3×3 box.
2. **Anti-Knight** — equal digits cannot be separated by a chess knight's move (`±1, ±2` or `±2, ±1`).
3. **Killer Cages** — dashed blue cages (with subtle pastel tints) whose digits are distinct and sum to the target number in the top-left corner.
4. **Thermometers** — gray paths where digits strictly increase from the circular bulb to the tip.
5. **Kropki Dots** — white dots mark consecutive adjacent digits (`|a - b| = 1`); black dots mark a 2:1 ratio (`a = 2b` or `b = 2a`).
6. **German Whispers** — green lines where adjacent digits differ by at least 5 (`|a - b| >= 5`, forbidding `5` on the line).
7. **Arrow Sums** — purple circles whose digit equals the sum of digits along the attached arrow shaft.

Each seeded puzzle is generated from a random Anti-Knight solution and greedily pruned down toward **3 given digits**, verified by an exhaustive constraint solver to have **exactly one solution** under all seven rules.

## Spaces

- **Observation**: RGB image (`760 × 1020 × 3`, `uint8`) showing the 9×9 grid with `R1`–`R9` / `C1`–`C9` coordinates, givens, cages, thermometers, German whispers, arrows, Kropki dots, and rules legend.
- **Action**: `MultiDiscrete([9] * 81)` — row-major grid of 81 values `0..8` representing digits `1..9`.
- **Reward**: `1.0` if every rule is satisfied, `0.0` otherwise (single-step episode).

## Benchmark

```sh
uv run --extra bench python -m worlds.bench <provider:model> --env sudoku
```
