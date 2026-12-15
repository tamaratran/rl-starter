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
    """Log band energies for three consecutive slices of the click."""
    size = int(WINDOW * rate)
    parts = []
    for slice_ in range(3):
        clip = audio[max(0, at - size // 8 + slice_ * size // 2) :][:size]
        clip = np.pad(clip, (0, size - len(clip)))
        power = np.abs(np.fft.rfft(clip * np.hanning(size))) ** 2
        bands = np.array_split(power[: len(power) // 2], 48)
        parts.append(np.log(np.array([band.mean() for band in bands]) + 1e-12))
    level = np.concatenate(parts)
    return level - level.mean()


class Listener:
    """Nearest labelled click wins. Calibration clicks with no key press, such as releases, are learnt as noise."""

    def fit(self, audio, rate, presses, reach=0.08):
        clicks = onsets(audio, rate)
        times = np.array([time for time, _ in presses]) * rate
        self.keys, sounds = [], []
        for click in clicks:
            nearest = np.abs(times - click).argmin() if len(times) else 0
            pressed = len(times) and abs(times[nearest] - click) <= reach * rate
            self.keys.append(presses[nearest][1] if pressed else "")
            sounds.append(features(audio, rate, click))
        self.sounds = np.array(sounds)
        return self

    def hear(self, audio, rate, neighbours=5):
        if not self.keys:
            return ""
        heard = ""
        for at in onsets(audio, rate):
            gaps = np.linalg.norm(self.sounds - features(audio, rate, at), axis=1)
            votes = {}
            for i in gaps.argsort()[:neighbours]:
                votes[self.keys[i]] = votes.get(self.keys[i], 0) + 1 / (gaps[i] + 1e-9)
            heard += max(votes, key=votes.get)
        return heard


def attempt(env, seed, options):
    audio, info = env.reset(seed=seed, options=options)
    labelled = info["calibration"]
    listener = Listener().fit(
        labelled["audio"], info["sample_rate"], labelled["presses"]
    )
    guess = listener.hear(audio[: info["samples"]], info["sample_rate"])
    *_, result = env.step(guess)
    return guess, result
