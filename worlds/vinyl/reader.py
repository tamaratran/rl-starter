"""Read the tune back from the photograph alone, by measuring each groove's waves."""

import numpy as np

from .photo import FIELD, PITCH, PX, TURN, hertz


def trace(picture):
    """Each groove's height in pixels at every column where all grooves were found."""
    grey = np.asarray(picture, float)[: int(FIELD[1] * PX), :, 1]
    k = np.ones(9) / 9
    grey = np.apply_along_axis(lambda row: np.convolve(row, k, "same"), 1, grey)
    dark = grey < np.median(grey) * 0.55  # the groove's shadowed wall
    columns = []
    for x in range(dark.shape[1]):
        edges = np.flatnonzero(np.diff(np.r_[0, dark[:, x], 0]))
        runs = edges.reshape(-1, 2)
        runs = runs[(runs[:, 1] - runs[:, 0]) >= 2]
        columns.append(runs.mean(1))
    count = int(np.median([len(c) for c in columns]))
    xs = np.array([x for x, c in enumerate(columns) if len(c) == count])
    return xs, np.array([columns[x] for x in xs]).T


def read(picture, radius, notes, count):
    """The names of the `count` notes, given how far out the first one's groove is."""
    xs, lines = trace(picture)
    lines = lines[1 : 1 + count]  # the first groove is the silent one
    along = (xs / PX - FIELD[0] / 2)[:, None]
    names = []
    for k, line in enumerate(lines):
        r = radius - PITCH * k
        arc = r * np.arcsin(np.clip(along / r, -1, 1))  # mm along the groove
        base = arc ** np.arange(4)
        best = None
        for note in notes:
            wave = 2 * np.pi * r / TURN / hertz(note)  # mm: groove speed over pitch
            turns = 2 * np.pi * arc / wave
            basis = np.hstack(
                [base, *[f(h * turns) for h in (1, 2, 3) for f in (np.sin, np.cos)]]
            )
            left = line - basis @ np.linalg.lstsq(basis, line, rcond=None)[0]
            score = float(left @ left)
            if best is None or score < best[0]:
                best = (score, note)
        names.append(best[1])
    return names
