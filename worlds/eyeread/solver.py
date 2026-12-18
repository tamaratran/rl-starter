"""A reference watcher that names the page from the frames and the printed pages alone.

It knows what a face is, not who is reading: it finds the two irises as dark discs, measures
them against the eyebrows above, scales the result to the clip's own range, and fits it to
each candidate's lines.
"""

import numpy as np
from PIL import Image, ImageFilter

from . import COLUMN, FOOT, MARGIN, PAPER, PITCH, TOP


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


def grey(frame):
    return np.asarray(Image.fromarray(frame).convert("L"), float)


def blurred(picture, radius):
    return np.asarray(
        Image.fromarray(picture).filter(ImageFilter.GaussianBlur(radius)), float
    )


def irises(video):
    """Roughly where the two irises are: two dark discs, level, and as far apart as their size says."""
    best = (0, None, None)
    for frame in video[len(video) // 8 :: max(1, len(video) // 6)]:
        soft = blurred(grey(frame).astype(np.uint8), 0.8)
        ys, xs = np.mgrid[50:250:2.0, 110:530:2.0]  # above the book, near the middle
        for radius in np.arange(7, 15.5, 0.5):
            left, right = rim(soft, xs, ys, radius)
            score = np.minimum(left, right)
            peaks = []
            for _ in range(6):
                row, column = np.unravel_index(np.argmax(score), score.shape)
                peaks.append((score[row, column], xs[row, column], ys[row, column]))
                score[max(0, row - 8) : row + 9, max(0, column - 12) : column + 13] = 0
            for one in peaks:
                for other in peaks:
                    apart = other[1] - one[1]
                    if (
                        abs(SIZE * apart / radius - 1) < 0.12
                        and abs(other[2] - one[2]) < 0.1 * apart
                        and min(one[0], other[0]) > best[0]
                    ):
                        best = (min(one[0], other[0]), one[1:], other[1:])
    return list(best[1:])


def sample(light, xs, ys):
    """The picture between its pixels."""
    x0 = np.clip(np.floor(xs).astype(int), 0, light.shape[1] - 2)
    y0 = np.clip(np.floor(ys).astype(int), 0, light.shape[0] - 2)
    fx, fy = xs - x0, ys - y0
    top = light[y0, x0] * (1 - fx) + light[y0, x0 + 1] * fx
    low = light[y0 + 1, x0] * (1 - fx) + light[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + low * fy


SIZE = 0.0922  # an iris is this much of the way from one pupil to the other
ARCS = np.radians(
    np.arange(-25, 46, 10)
)  # the sides of the iris that the lids leave bare


def rim(light, xs, ys, radius):
    """How sharply the picture brightens across a circle of `radius` about each (x, y): both sides."""
    step = max(1.0, 0.16 * radius)
    sides = []
    for way in (1, -1):
        cos, sin = way * np.cos(ARCS), np.sin(ARCS)
        outer = sample(
            light,
            xs[..., None] + (radius + step) * cos,
            ys[..., None] + (radius + step) * sin,
        )
        inner = sample(
            light,
            xs[..., None] + (radius - step) * cos,
            ys[..., None] + (radius - step) * sin,
        )
        sides.append((outer - inner).mean(axis=-1))
    return sides


def pupil(light, x, y, apart):
    """The middle of the iris near (x, y) and how sure it is: a dark disc of known size on white."""
    radius = (
        SIZE * apart
    )  # an iris is under a fifth of the way from one pupil to the other
    soft = blurred(np.clip(light, 0, 255).astype(np.uint8), 0.8)
    wide, high = 0.3 * apart, 0.2 * apart
    ys, xs = np.mgrid[y - high : y + high + 0.5 : 1.0, x - wide : x + wide + 0.5 : 1.0]
    left, right = rim(soft, xs, ys, radius)
    score = np.minimum(left, right)
    row, column = np.unravel_index(np.argmax(score), score.shape)
    x, y = xs[row, column], ys[row, column]
    ys, xs = np.mgrid[y - 1.5 : y + 1.6 : 0.25, x - 1.5 : x + 1.6 : 0.25]
    left, right = rim(soft, xs, ys, radius)
    total = left + right
    weight = np.clip(total - 0.8 * total.max(), 0, None)
    x, y = (xs * weight).sum() / weight.sum(), (ys * weight).sum() / weight.sum()
    # Up and down the lids hide the rim, so the black of the pupil says how high the eye is turned.
    ys, xs = np.mgrid[
        y - radius : y + radius + 0.1 : 0.5, x - 0.45 * radius : x + 0.46 * radius : 0.5
    ]
    disc = sample(soft, xs, ys)
    black = np.clip(np.percentile(disc, 22) - disc, 0, None)
    return x, (ys * black).sum() / black.sum(), score[row, column]


GRID = 100  # samples from one pupil to the other in the levelled picture of the brows


def brows(light, left, right):
    """The strip holding both eyebrows, levelled and scaled by the line between the pupils."""
    left, right = np.array(left), np.array(right)
    across = (right - left) / GRID
    down = np.array((-across[1], across[0]))
    middle = (left + right) / 2
    vs, us = np.mgrid[-50:-13, -98:99]
    strip = sample(
        light,
        middle[0] + us * across[0] + vs * down[0],
        middle[1] + us * across[1] + vs * down[1],
    )
    return strip


def slide(strip, model, reach=9):
    """How far the levelled brows sit from where `model` had them, to a part of a sample."""
    core = model[reach:-reach, reach:-reach]
    core = core - core.mean()
    size = np.sqrt((core**2).sum())
    match = np.zeros((2 * reach + 1, 2 * reach + 1))
    for dy in range(2 * reach + 1):
        for dx in range(2 * reach + 1):
            part = strip[dy : dy + core.shape[0], dx : dx + core.shape[1]]
            part = part - part.mean()
            match[dy, dx] = (part * core).sum() / (
                size * np.sqrt((part**2).sum()) + 1e-9
            )
    by, bx = np.unravel_index(np.argmax(match), match.shape)
    if match[by, bx] < 0.6 or not (0 < by < 2 * reach and 0 < bx < 2 * reach):
        return None
    fine = []
    for line in (match[by, bx - 1 : bx + 2], match[by - 1 : by + 2, bx]):
        bend = line[0] - 2 * line[1] + line[2]
        fine.append(0.5 * (line[0] - line[2]) / bend if bend < 0 else 0.0)
    return (bx - reach + fine[0]) / GRID, (by - reach + fine[1]) / GRID


def track(video):
    """In each frame, how far the irises have turned in the head, in eye-spacings; None in a blink.

    The irises are found one by one; the brows, levelled by the irises, say where the head is.
    """
    eyes = [np.array(eye, float) for eye in irises(video)]
    apart = float(eyes[1][0] - eyes[0][0])
    lights = [grey(frame) for frame in video]
    seen, known = [], []
    for light in lights:
        pair = [pupil(light, *eye, apart) for eye in eyes]
        seen.append(pair)
        gap = np.subtract(pair[1][:2], pair[0][:2])
        clear = min(pair[0][2], pair[1][2])
        known.append(clear)
        if (
            clear > 0.62 * np.median(known)
            and abs(gap[0] / apart - 1) < 0.06
            and abs(gap[1]) < 0.08 * apart
        ):
            eyes = [np.array(spot[:2]) for spot in pair]
            apart = float(gap[0])
    sure = np.median([min(pair[0][2], pair[1][2]) for pair in seen])
    wide = np.median([pair[1][0] - pair[0][0] for pair in seen])
    good = [
        min(pair[0][2], pair[1][2]) > 0.62 * sure
        and abs(np.hypot(*np.subtract(pair[1][:2], pair[0][:2])) / wide - 1) < 0.05
        for pair in seen
    ]
    start = next((i for i in range(len(video) // 2, len(video)) if good[i]), None)
    if start is None:
        return [None] * len(video)
    model = brows(lights[start], seen[start][0][:2], seen[start][1][:2])
    found = []
    for light, pair, fine in zip(lights, seen, good):
        moved = slide(brows(light, pair[0][:2], pair[1][:2]), model) if fine else None
        found.append(None if moved is None else (-moved[0], -moved[1]))
    return found


def watch(video):
    """Which frames show reading, and how far across the page the eyes were in each.

    Only side to side: a head tips to follow a page down, so the eyes hardly move that way.
    The way down the page comes from counting the sweeps back to the left.
    """
    found = track(video)
    seen = np.array(
        [np.nan if spot is None else -spot[0] for spot in found]
    )  # the camera faces the reader
    when = np.flatnonzero(~np.isnan(seen))
    when = when[
        (when >= 2) & (when < len(video) - 2)
    ]  # without the looks at the camera
    seen = seen[when]
    low, high = np.percentile(seen, (4, 96))
    return when, 0.04 + 0.9 * (seen - low) / (high - low)


def path(lines, step=0.05):
    """How far across each point is, along every printed line in reading order."""
    points = []
    for _, left, right in lines:
        first, last = left + 0.04, max(left + 0.04, right - 0.05)
        points += list(
            np.linspace(first, last, max(2, round((last - first) / step) + 1))
        )
    return np.array(points)


def distance(when, seen, ideal, pace, wide=0.08, loose=2.5, back=4, ahead=16):
    """How badly a page explains the gaze: the eyes move along its lines at the clip's own pace.

    Each frame sits somewhere on the page's path. From one frame to the next the place moves on
    by about `pace` points, sometimes a little back, and the gaze seen should be near it.
    """
    off = np.minimum(
        ((seen[:, None] - ideal[None]) / wide) ** 2, 9.0
    )  # a glance away costs no more
    total = np.full(len(ideal), np.inf)
    total[:4] = off[0, :4]
    for index in range(1, len(seen)):
        gap = when[index] - when[index - 1]
        best = np.full(len(ideal), np.inf)
        for move in range(-back, min(ahead * gap, len(ideal) - 1) + 1):
            cost = ((move - pace * gap) / (loose * np.sqrt(gap))) ** 2
            if move >= 0:
                best[move:] = np.minimum(best[move:], total[: len(ideal) - move] + cost)
            else:
                best[:move] = np.minimum(best[:move], total[-move:] + cost)
        total = best + off[index]
    return total[-4:].min()


def follow(video, pages):
    """The candidate whose lines the eyes swept, read from the pictures alone."""
    when, seen = watch(video)
    steps = np.diff(seen)[np.diff(when) == 1]
    pace = np.median(steps[(steps > 0) & (steps < 0.5)]) / 0.05
    scores = [distance(when, seen, path(layout(sheet)), pace) for sheet in pages]
    return int(np.argmin(scores))
