"""Build takes from the public Keystroke-Datasets recordings (MIT, github.com/JBFH-Dev/Keystroke-Datasets).

Each source file holds 25 presses of one key. The first presses of every letter become the labelled
calibration part; the held-out presses are spliced into a pangram and a random-letter stretch.
"""

import argparse
import json
import subprocess
import wave
from pathlib import Path

import numpy as np

from . import LETTERS

RATE = 48000
PRESSES, LABELLED = 25, 15
BEFORE, AFTER, SPACING = 0.04, 0.26, 0.32
PANGRAM = "thequickbrownfoxjumpsoverthelazydog" * 2


def read(path):
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(RATE),
    ]
    raw = subprocess.run(
        [*command, "-f", "f32le", "-"], capture_output=True, check=True
    )
    return np.frombuffer(raw.stdout, dtype="<f4")


def presses(audio):
    """The loudest well-separated onsets, in time order."""
    step = RATE // 500
    level = np.sqrt(
        (audio[: len(audio) // step * step].reshape(-1, step) ** 2).mean(axis=1)
    )
    taken, order = [], np.argsort(level)[::-1]
    for i in order:
        if all(abs(i - j) > 0.2 * 500 for j in taken):
            taken.append(i)
        if len(taken) == PRESSES:
            break
    starts = []
    for peak in sorted(taken):
        rise = peak
        while rise > 0 and level[rise - 1] > 0.2 * level[peak] and peak - rise < 25:
            rise -= 1
        starts.append(rise * step)
    return [
        audio[max(0, s - int(BEFORE * RATE)) :][: int((BEFORE + AFTER) * RATE)]
        for s in starts
    ]


def build(source, take, seed=0):
    rng = np.random.default_rng(seed)
    clips = {}
    for key in LETTERS:
        path = next(p for p in Path(source).iterdir() if p.stem.lower() == key)
        clips[key] = presses(read(path))
    plan = {
        "calibration": [(k, i) for i in range(LABELLED) for k in LETTERS],
        "sentences": [(k, int(rng.integers(LABELLED, PRESSES))) for k in PANGRAM],
        "random": [
            (str(k), int(rng.integers(LABELLED, PRESSES)))
            for k in rng.choice(list(LETTERS), 70)
        ],
    }
    total = sum(len(p) for p in plan.values()) * (SPACING + 0.08) + 5
    audio, events, t = np.zeros(int(total * RATE), dtype=np.float32), [], 0.5
    for part, keys in plan.items():
        for key, index in keys:
            clip = clips[key][index]
            at = int(t * RATE)
            audio[at : at + len(clip)] += clip
            events.append(
                {"type": "keydown", "part": part, "key": key, "t": (t + BEFORE) * 1000}
            )
            t += SPACING + float(rng.uniform(0, 0.08))
        t += 1.0
    audio = audio[: int(t * RATE)]
    audio = audio / np.abs(audio).max() * 0.9
    take = Path(take)
    take.mkdir(parents=True, exist_ok=True)
    with wave.open(str(take / "audio.wav"), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((audio * 32767).astype("<i2").tobytes())
    (take / "keys.json").write_text(
        json.dumps({"source": str(source), "events": events})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="a folder of per-key WAV files")
    parser.add_argument("take", type=Path)
    args = parser.parse_args()
    build(args.source, args.take)
