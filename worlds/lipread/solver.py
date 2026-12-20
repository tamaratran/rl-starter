"""A reference lip reader: measure how far the mouth is open in each frame, then find the
sentence whose sounds would open and shut it that way. It sees only what a model is sent."""

import numpy as np

from . import FPS, SHAPES, shapes


def grey(frame):
    return frame.astype(np.float32).mean(axis=-1)


def shift(still, frame, reach=12):
    """How far the camera moved between two pictures, judged above the mouth."""
    best, where = np.inf, (0, 0)
    rows = slice(reach, still.shape[0] // 2)
    cols = slice(reach, still.shape[1] - reach)
    small = still[rows, cols][::3, ::3]
    for dy in range(-reach, reach + 1, 2):
        for dx in range(-reach, reach + 1, 2):
            moved = frame[
                rows.start + dy : rows.stop + dy, cols.start + dx : cols.stop + dx
            ]
            miss = np.abs(moved[::3, ::3] - small).mean()
            if miss < best:
                best, where = miss, (dy, dx)
    return where


def gape(video):
    """How much each frame's mouth differs from the first frame's shut mouth."""
    still = grey(video[0])
    reach = 12
    change = []
    for frame in video:
        picture = grey(frame)
        dy, dx = shift(still, picture, reach)
        moved = np.roll(picture, (-dy, -dx), axis=(0, 1))
        change.append(np.abs(moved - still)[reach:-reach, reach:-reach])
    change = np.stack(change)
    # The mouth is where the picture changes most over the clip.
    busy = change.var(axis=0)
    mask = busy > np.quantile(busy, 0.985)
    seen = change[:, mask].mean(axis=1)
    seen = seen - np.quantile(seen, 0.1)
    return np.clip(seen / max(np.quantile(seen, 0.98), 1e-6), 0, 1.5)


def expected(sentence):
    """How far the mouth would be open in each frame at an even, typical pace."""
    times, heights, now = [0.0], [0.0], 0.1
    for shape, stress, vowel, _ in shapes(sentence):
        if shape is None:
            now += 0.03
            continue
        long = (0.145 if stress else 0.085) if vowel else 0.075
        times.append(now + long / 2)
        heights.append(SHAPES[shape]["open"] * (1.0 if stress or not vowel else 0.8))
        now += long
    times.append(now + 0.1)
    heights.append(0.0)
    return np.interp(np.arange(0, times[-1], 1 / FPS), times, heights)


POSE = ("open", "round", "lift", "tongue", "bite")


def posed(sentence, wide=0.9):
    """The whole mouth shape in each frame at an even pace: opening, rounding and the rest."""
    times, rows, now = [0.0], [np.zeros(len(POSE))], 0.1
    for shape, stress, vowel, _ in shapes(sentence):
        if shape is None:
            now += 0.03
            continue
        long = (0.145 if stress else 0.085) if vowel else 0.075
        row = np.array([SHAPES[shape].get(name, 0.0) for name in POSE])
        row[0] *= wide * (1.0 if stress or not vowel else 0.8)
        times.append(now + long / 2)
        rows.append(row)
        now += long
    times.append(now + 0.1)
    rows.append(np.zeros(len(POSE)))
    grid, rows = np.arange(0, times[-1], 1 / FPS), np.array(rows)
    return np.stack([np.interp(grid, times, column) for column in rows.T], axis=1)


def distance(seen, wanted):
    """The cheapest way to lay the sounds along the frames in order, each on one or more."""
    seen = np.asarray(seen, float).reshape(len(seen), -1)
    wanted = np.asarray(wanted, float).reshape(len(wanted), -1)
    cost = np.abs(seen[:, None] - wanted[None, :]).sum(axis=-1)
    total = np.full(cost.shape, np.inf)
    total[0, 0] = cost[0, 0]
    for n in range(1, len(seen)):
        stay = total[n - 1]
        step = np.concatenate([[np.inf], total[n - 1, :-1]])
        skip = np.concatenate([[np.inf, np.inf], total[n - 1, :-2] + 0.15])
        total[n] = cost[n] + np.minimum(np.minimum(stay, step), skip)
    return total[-1, -1] / len(seen)


def follow(video, sentences):
    seen = gape(video)
    return int(np.argmin([distance(seen, expected(each)) for each in sentences]))
