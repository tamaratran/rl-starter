"""Fill the asked cells from the text alone, the way a careful reader would."""

import re

from . import SIZE, fillings

EVERY = set(range(1, SIZE + 1))
CELL = re.compile(
    r"Cell ([A-Z]+) is at row (\d+), column (\d+), in the box of rows (\d+)-\d+, columns (\d+)-"
)
LINE = re.compile(
    r"(?m)^(Row|Column|The box of rows) (\d+)(?:-\d+, columns (\d+))?[^\n]*:\n((?:[\dA-Z_ ]+\n)+)"
)


def cells(puzzle):
    """Each asked cell's name with its row, its column and its box's top left corner."""
    return {
        name: (int(row), int(col), (int(top), int(left)))
        for name, row, col, top, left in CELL.findall(puzzle)
    }


def lines(puzzle):
    """Each asked cell's name with its row, column and box, as lists of the numbers still shown."""
    shown = {}
    for kind, at, left, body in LINE.findall(puzzle):
        key = (int(at), int(left)) if left else (kind, int(at))
        shown[key] = [int(n) for n in body.split() if n.isdigit()]
    return {
        name: (shown["Row", row], shown["Column", col], shown[held])
        for name, (row, col, held) in cells(puzzle).items()
    }


def fits(puzzle, use=3):
    """The numbers missing from every one of the first `use` lines through each cell."""
    out = {}
    for name, parts in lines(puzzle).items():
        out[name] = set(EVERY)
        for part in parts[:use]:
            out[name] -= set(part)
    return out


def solve(puzzle, alone=False, guess=True, tried=None):
    """The number each asked cell must hold, in the order the cells are named.

    Cells are filled as they come down to one number, and numbers placed as they come down to
    one cell of their box; when that stops, a number is tried and followed until it breaks a
    rule, unless `guess` is off, and then a puzzle that needs it raises. With `alone`, each
    cell is read on its own and gets the smallest number that fits it.
    """
    left, where = fits(puzzle), cells(puzzle)
    if alone:
        return [min(numbers) for numbers in left.values()]
    groups = {}
    for name, (row, _, held) in where.items():
        groups.setdefault(("row", row), []).append(name)
        groups.setdefault(held, []).append(name)
    rows = [group for key, group in groups.items() if key[0] == "row"]
    boxes = [group for key, group in groups.items() if key[0] != "row"]
    found = fillings(left, rows, boxes, 1, guess, tried)
    if not found:
        raise ValueError("Filling in what is forced does not finish this puzzle")
    return [found[0][name] for name in left]
