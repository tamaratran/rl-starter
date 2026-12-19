"""A reference listener: pair the calls by voice from the audio alone, then find the pair
whose two sentences disagree. It uses only what the environment hands out."""

from itertools import combinations

import numpy as np

from . import RATE, room, suspects


def pitch(audio):
    """The voice's typical pitch in hertz, from the loud, clearly voiced stretches."""
    size, found = 1024, []
    loud = np.abs(audio).max()
    for start in range(0, len(audio) - size, size // 2):
        piece = audio[start : start + size] * np.hanning(size)
        if np.abs(piece).max() < 0.15 * loud:
            continue
        again = np.correlate(piece, piece, "full")[size - 1 :]
        low, high = RATE // 320, RATE // 75
        lag = low + int(np.argmax(again[low:high]))
        if again[lag] > 0.45 * again[0]:
            found.append(RATE / lag)
    return float(np.median(found)) if found else 0.0


def colour(audio):
    """The voice's average spectrum in the band a telephone carries, with level taken out."""
    size = 512
    starts = np.arange(0, len(audio) - size, size // 2)
    frames = audio[starts[:, None] + np.arange(size)] * np.hanning(size)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    loud = power.sum(axis=1) > 0.1 * power.sum(axis=1).max()
    hertz = np.fft.rfftfreq(size, 1 / RATE)
    band = (hertz > 500) & (hertz < 3000)
    shape = np.log(power[loud][:, band].mean(axis=0) + 1e-9)
    # Smooth away the harmonics and take out the handset's overall tilt.
    shape = np.convolve(shape, np.ones(9) / 9, mode="valid")
    ramp = np.arange(len(shape))
    return shape - np.polyval(np.polyfit(ramp, shape, 1), ramp)


def unlike(recordings):
    """How unlike each two calls' voices are: mostly pitch, then the colour of the voice."""
    pitches = [pitch(each) for each in recordings]
    colours = [colour(each) for each in recordings]
    count = len(recordings)
    apart = np.zeros((count, count))
    for one, other in combinations(range(count), 2):
        tone = abs(np.log2(max(pitches[one], 1) / max(pitches[other], 1))) * 12
        hue = np.abs(colours[one] - colours[other]).mean()
        apart[one, other] = apart[other, one] = tone + 6.0 * hue
    return apart


def pair(apart):
    """The pairing of all calls into guests with the least total difference in voice."""
    best = (np.inf, [])

    def search(left, cost, made):
        nonlocal best
        if cost >= best[0]:
            return
        if not left:
            best = (cost, made)
            return
        first = left[0]
        for other in left[1:]:
            rest = [n for n in left if n not in (first, other)]
            search(rest, cost + apart[first, other], [*made, (first, other)])

    search(list(range(len(apart))), 0.0, [])
    return best[1]


def listen(recordings, statements):
    """The two calls, numbered from 0, of the guest whose sentences disagree."""
    apart = unlike(recordings)
    pairs = pair(apart)
    odd = [p for p in pairs if room(statements[p[0]]) != room(statements[p[1]])]
    if len(odd) == 1:
        return odd[0]
    # The pairing was wrong somewhere: take the closest voices the words still allow.
    return min(suspects(statements), key=lambda p: apart[p[0], p[1]])
