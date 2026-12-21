"""Recover the keys a person typed from a microphone recording of the keyboard."""

import json
import wave
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

LETTERS = "abcdefghijklmnopqrstuvwxyz"
BACKSPACE, OTHER = "<", "?"
KEYS = LETTERS + " " + BACKSPACE + OTHER
PARTS = ("calibration", "sentences", "random")
TAKES = Path(__file__).with_name("takes")  # recorded takes kept in the repo
LEAD, TAIL = 0.25, 0.4
WIDTH, HEIGHT = 960, 256
PASS = 0.9


def symbol(key):
    key = key.lower()
    if key in LETTERS or key == " ":
        return key
    return BACKSPACE if key == "backspace" else OTHER


def load(take):
    take = Path(take)
    with wave.open(str(take / "audio.wav")) as file:
        if file.getnchannels() != 1 or file.getsampwidth() != 2:
            raise ValueError("Takes need 16-bit mono audio")
        rate = file.getframerate()
        audio = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
    log = json.loads((take / "keys.json").read_text())
    presses = {part: [] for part in PARTS}
    for event in log["events"]:
        if event["type"] == "keydown" and event.get("part") in presses:
            presses[event["part"]].append((event["t"] / 1000, symbol(event["key"])))
    return audio.astype(np.float32) / 32768, rate, presses


def around(audio, rate, presses, first, last):
    """The start time and audio of a run of presses, stopping halfway to the neighbouring presses."""
    times = sorted(t for part in presses.values() for t, _ in part)
    before = [t for t in times if t < first]
    after = [t for t in times if t > last]
    start = max(first - LEAD, (before[-1] + first) / 2 if before else 0)
    stop = min(last + TAIL, (after[0] + last) / 2 if after else last + TAIL)
    return start, audio[int(start * rate) : int(stop * rate)]


def distance(guess, truth):
    row = list(range(len(truth) + 1))
    for i, a in enumerate(guess, 1):
        previous, row[0] = row[0], i
        for j, b in enumerate(truth, 1):
            previous, row[j] = (
                row[j],
                min(row[j] + 1, row[j - 1] + 1, previous + (a != b)),
            )
    return row[-1]


def spectrogram(audio, rate, width=WIDTH, height=HEIGHT):
    size = 1024
    hop = max(1, (len(audio) - size) // width)
    starts = np.arange(0, max(1, len(audio) - size), hop)[:width]
    frames = np.stack(
        [
            np.pad(audio[s : s + size], (0, max(0, s + size - len(audio))))
            for s in starts
        ]
    )
    power = np.abs(np.fft.rfft(frames * np.hanning(size), axis=1)) ** 2
    bins = np.linspace(0, power.shape[1] - 1, height).astype(int)
    level = 10 * np.log10(power[:, bins] + 1e-10)
    level = np.clip((level - level.max() + 80) / 80, 0, 1).T[::-1]
    image = np.zeros((height, width, 3), dtype=np.uint8)
    shade = (level * 255).astype(np.uint8)
    image[:, : shade.shape[1]] = np.stack(
        [shade, shade // 2 + shade // 4, 255 - shade // 2], axis=2
    )
    return image


class Keysound(gym.Env):
    """One submission per episode: hear a stretch of typing and name every key pressed.

    The observation is mono audio padded with silence; `info["samples"]` is its true length.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, take=None, render_mode=None, max_seconds=120, rate=48000):
        self.take, self.render_mode = take, render_mode
        self.observation_space = spaces.Box(
            -1, 1, (max_seconds * rate,), dtype=np.float32
        )
        self.action_space = spaces.Text(min_length=0, max_length=4096, charset=KEYS)
        self.guess = ""  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        take = options.get("take", self.take)
        if take is None:
            raise ValueError("Name a recorded take")
        part, count = options.get("part", "sentences"), options.get("keys")
        if part not in PARTS[1:]:
            raise ValueError("Unknown typing part")
        audio, self.rate, presses = load(take)
        answer = presses[part]
        if not answer:
            raise ValueError("The take has no key presses in this part")
        if count is not None:
            if not 1 <= count <= len(answer):
                raise ValueError("The part has fewer key presses than requested")
            first = int(self.np_random.integers(len(answer) - count + 1))
            answer = answer[first : first + count]

        def clip(first, last):
            return around(audio, self.rate, presses, first, last)

        _, heard = clip(answer[0][0], answer[-1][0])
        limit = self.observation_space.shape[0]
        if len(heard) > limit:
            raise ValueError("The typing stretch is longer than the observation limit")
        self.samples = len(heard)
        self.audio = np.pad(heard, (0, limit - len(heard)))
        self.answer = "".join(key for _, key in answer)
        self.guess = None
        info = {
            "sample_rate": self.rate,
            "samples": self.samples,
            "keys": len(self.answer),
        }
        labelled = presses["calibration"]
        if labelled:
            start, sound = clip(labelled[0][0], labelled[-1][0])
            info["calibration"] = {
                "audio": sound,
                "presses": [(round(t - start, 4), key) for t, key in labelled],
            }
        return self.audio, info

    def step(self, action):
        if self.guess is not None:
            raise RuntimeError("The keys have already been submitted")
        if not isinstance(action, str) or any(key not in KEYS for key in action):
            raise ValueError(
                "Submit the keys as letters, spaces, < for backspace and ? for other keys"
            )
        self.guess = action
        errors = distance(action, self.answer)
        accuracy = max(0.0, 1 - errors / len(self.answer))
        info = {
            "errors": errors,
            "keys": len(self.answer),
            "accuracy": accuracy,
            "success": accuracy >= PASS,
            "reason": "keys recovered" if accuracy >= PASS else "too many wrong keys",
        }
        return self.audio, accuracy, True, False, info

    def render(self):
        return spectrogram(self.audio[: self.samples], self.rate)
