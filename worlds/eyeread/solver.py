"""A reference watcher that names the page from the frames and the printed pages alone."""

import numpy as np

from . import (
    BROW,
    BROW_Y,
    COLUMN,
    EYE_Y,
    FOOT,
    MARGIN,
    PAPER,
    PITCH,
    TOP,
    TRAVEL_X,
    TRAVEL_Y,
)


def layout(sheet):
    """Each printed line of a page picture as (down, left, right) fractions."""
    lines = (sheet.shape[0] - TOP - FOOT) // PITCH
    found = []
    for row in range(lines):
        strip = sheet[TOP + row * PITCH : TOP + (row + 1) * PITCH]
        ink = np.flatnonzero(
            (np.abs(strip.astype(int) - PAPER).sum(axis=2) > 90).any(axis=0)
        )
        if len(ink):
            left, right = (ink[0] - MARGIN) / COLUMN, (ink[-1] + 1 - MARGIN) / COLUMN
            found.append(((row + 0.5) / lines, left, right))
    return found


def gaze(frame):
    """Where on the page the eyes rest in one frame, or None during a blink."""
    brow = np.abs(frame.astype(int) - BROW).sum(axis=2) < 15
    brow[BROW_Y + 16 :] = False  # the mouth is drawn in the same colour
    rows, columns = np.nonzero(brow)
    if not len(rows):
        return None
    middle = columns.mean()
    dark = np.clip((150 - frame.astype(float).sum(axis=2)) / 60, 0, 1)
    spots = []
    for side in (-1, 1):
        chosen = (columns > middle) == (side > 0)
        ex = columns[chosen].mean()
        ey = rows[chosen].mean() - 2.5 + EYE_Y - BROW_Y
        box = dark[round(ey) - 9 : round(ey) + 14, round(ex) - 26 : round(ex) + 27]
        if box.sum() < 30:
            return None
        ys, xs = np.mgrid[: box.shape[0], : box.shape[1]]
        # Only the black pupil: the lid hides part of the iris but never the pupil's lower half.
        spots.append(
            (
                (xs * box).sum() / box.sum() + round(ex) - 26 - ex,
                (ys * box).sum() / box.sum() + round(ey) - 9 - ey,
            )
        )
    across, down = np.mean(spots, axis=0)
    return (1 - across / TRAVEL_X) / 2, ((down - 2) / TRAVEL_Y + 1) / 2


def path(lines, step=0.05):
    """Points along every printed line in reading order."""
    points = []
    for down, left, right in lines:
        first, last = left + 0.04, max(left + 0.04, right - 0.05)
        count = max(2, round((last - first) / step) + 1)
        points += [(across, down) for across in np.linspace(first, last, count)]
    return np.array(points)


def distance(seen, ideal, skip=0.002):
    """Cost of laying the seen gaze along a page's path in order; unread stretches cost a little."""
    cost = ((seen[:, None] - ideal[None]) ** 2 * (1, 4)).sum(axis=2)
    total = np.full((len(seen) + 1, len(ideal) + 1), np.inf)
    total[0, 0] = 0
    for i in range(1, len(seen) + 1):
        for j in range(1, len(ideal) + 1):
            stay = min(total[i - 1, j], total[i - 1, j - 1]) + cost[i - 1, j - 1]
            total[i, j] = min(stay, total[i, j - 1] + skip)
    return total[-1, -1]


def follow(video, pages):
    """The candidate whose lines the eyes swept, read from the pictures alone."""
    seen = np.array([spot for spot in map(gaze, video) if spot is not None])
    return int(np.argmin([distance(seen, path(layout(sheet))) for sheet in pages]))
