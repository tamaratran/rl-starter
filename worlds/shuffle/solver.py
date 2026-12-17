"""A reference watcher that follows the card using only the frames."""

import numpy as np

from . import FELT, HEIGHT, RED, SHOWN, places


def follow(video):
    """The place where the face-up card ends, read from the video alone."""
    row = HEIGHT // 2
    first = video[0, row - 20 : row + 20]
    marked = (np.abs(first.astype(int) - RED).sum(axis=2) < 60).sum(axis=0)
    shown = float((np.arange(len(marked)) * marked).sum() / marked.sum())
    filled = (video[SHOWN, row] != FELT).any(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[0, filled, 0]))
    xs = [(a + b) // 2 for a, b in zip(edges[::2], edges[1::2])]
    assert xs == places(len(xs))
    at = int(np.argmin([abs(x - shown) for x in xs]))
    lifted = None
    for frame in video[SHOWN + 1 :]:
        empty = [i for i, x in enumerate(xs) if (frame[row, x] == FELT).all()]
        if empty:
            lifted = empty
        elif lifted:
            for a, b in zip(lifted[::2], lifted[1::2]):
                at = b if at == a else a if at == b else at
            lifted = None
    return at
