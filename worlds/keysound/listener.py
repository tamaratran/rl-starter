"""A small reference agent: learn each key's click from the calibration part, then label clicks."""

import numpy as np

WINDOW = 0.045


def envelope(audio, rate, hop=0.002):
    step = int(rate * hop)
    frames = audio[: len(audio) // step * step].reshape(-1, step)
    return np.sqrt((frames**2).mean(axis=1)), step


def onsets(audio, rate, gap=0.09):
    """Sample offsets where the level rises sharply after a quiet spell."""
    level, step = envelope(audio, rate)
    floor = np.median(level)
    threshold = floor + 0.15 * (np.percentile(level, 99.5) - floor)
    found, quiet_until = [], 0
    for i in np.flatnonzero(level > threshold):
        if i >= quiet_until:
            found.append(i * step)
            quiet_until = i + int(gap / 0.002)
    return np.array(found, dtype=int)


def features(audio, rate, at):
    size = int(WINDOW * rate)
    clip = audio[max(0, at - size // 8) :][:size]
    clip = np.pad(clip, (0, size - len(clip)))
    power = np.abs(np.fft.rfft(clip * np.hanning(size))) ** 2
    bands = np.array_split(power[: len(power) // 2], 48)
    level = np.log(np.array([band.mean() for band in bands]) + 1e-12)
    return level - level.mean()


class Listener:
    def fit(self, audio, rate, presses, reach=0.08):
        clicks = onsets(audio, rate)
        samples = {}
        for time, key in presses:
            if not len(clicks):
                break
            nearest = clicks[np.abs(clicks - time * rate).argmin()]
            if abs(nearest - time * rate) <= reach * rate:
                samples.setdefault(key, []).append(features(audio, rate, nearest))
        self.keys = sorted(samples)
        self.centres = np.array([np.mean(samples[key], axis=0) for key in self.keys])
        return self

    def hear(self, audio, rate):
        if not self.keys:
            return ""
        heard = [features(audio, rate, at) for at in onsets(audio, rate)]
        return "".join(
            self.keys[np.linalg.norm(self.centres - sound, axis=1).argmin()]
            for sound in heard
        )


def attempt(env, seed, options):
    audio, info = env.reset(seed=seed, options=options)
    labelled = info["calibration"]
    listener = Listener().fit(
        labelled["audio"], info["sample_rate"], labelled["presses"]
    )
    guess = listener.hear(audio[: info["samples"]], info["sample_rate"])
    *_, result = env.step(guess)
    return guess, result
