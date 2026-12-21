"""Fill the asked cells from the text alone, the way a careful reader would."""

import re

from . import ASKED, BLANK, SIZE

EVERY = set(range(1, SIZE + 1))


def lines(puzzle):
    """Each asked cell's row, column and box, as lists of the numbers still shown."""
    out = []
    for block in re.split(r"(?m)^(?=Cell [A-Z] is at )", puzzle):
        if not block.strip():
            continue
        rows = [
            line.split()
            for line in block.splitlines()
            if line and line[0] in "0123456789_?"
        ]
        row, col, box = rows[0], rows[1], [n for line in rows[2:] for n in line]
        out.append(
            [
                [int(n) for n in part if n not in (BLANK, ASKED)]
                for part in (row, col, box)
            ]
        )
    return out


def solve(puzzle, use=3):
    """The number each asked cell must hold; with `use` under 3, the smallest that fits those lines."""
    answers = []
    for parts in lines(puzzle):
        fits = set(EVERY)
        for part in parts[:use]:
            fits &= EVERY - set(part)
        answers.append(min(fits))
    return answers
