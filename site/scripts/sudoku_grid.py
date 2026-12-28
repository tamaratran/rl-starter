"""Export the masked Sudoku board with PYTHONPATH=. python site/scripts/sudoku_grid.py."""

import json
from pathlib import Path

from worlds.sudoku1000 import Sudoku1000

DATA = Path(__file__).resolve().parents[1] / "src" / "data"


def main():
    example = json.loads((DATA / "envInputs.json").read_text())["sudoku1000"]
    env = Sudoku1000(cells=18, blanks=10)
    puzzle, _ = env.reset(seed=0)
    if not example["prompt"].endswith(puzzle):
        raise ValueError("Sudoku grid does not match the saved example")
    # Row-major unsigned 16-bit cells, zero for every blank including the named ones.
    env.shown.astype("<u2").tofile(DATA / "sudoku1000.bin")


if __name__ == "__main__":
    main()
