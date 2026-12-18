"""A reference watcher that follows the card using only the frames."""

import numpy as np

from . import CARD_H, CARD_W, FELT, HEIGHT, LIFT, RED, SHOWN, places


def _score_pairing(frames, xs, row, pairs):
    """Score how well a candidate swap pairing explains the observed beat frames."""
    pace = len(frames) + 1
    total = 0.0
    for idx, frame in enumerate(frames, start=1):
        part = idx / pace
        for pair_idx, (a, b) in enumerate(pairs):
            amp = LIFT if pair_idx == 0 else LIFT * 0.62
            swing = amp * np.sqrt(np.sin(np.pi * part))
            for start, end, side in ((a, b, -1), (b, a, 1)):
                cx = round(xs[start] + (xs[end] - xs[start]) * part)
                cy = round(row + side * swing)
                top = max(0, cy - CARD_H // 2 + 4)
                bot = min(HEIGHT, cy + CARD_H // 2 - 4)
                left = max(0, cx - CARD_W // 2 + 4)
                right = min(frame.shape[1], cx + CARD_W // 2 - 4)
                patch = frame[top:bot, left:right]
                # Card interior is blue BACK, not green FELT.
                total += float((patch != FELT).any(axis=2).mean())
    return total


def _resolve_pairs(beat_frames, lifted, xs, row):
    if len(lifted) == 2:
        return [(lifted[0], lifted[1])]
    # Three possible pairings of 4 lifted slots: test all 3 against the actual moving card pixels.
    a, b, c, d = lifted
    candidates = [
        [(a, b), (c, d)],
        [(a, c), (b, d)],
        [(a, d), (b, c)],
    ]
    return max(
        candidates,
        key=lambda pairs: _score_pairing(beat_frames, xs, row, pairs),
    )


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
    lifted = set()
    beat_frames = []
    for frame in video[SHOWN + 1 :]:
        empty = [i for i, x in enumerate(xs) if (frame[row, x] == FELT).all()]
        if empty:
            lifted.update(empty)
            beat_frames.append(frame)
        elif lifted:
            for a, b in _resolve_pairs(beat_frames, sorted(lifted), xs, row):
                at = b if at == a else a if at == b else at
            lifted.clear()
            beat_frames = []
    return at
