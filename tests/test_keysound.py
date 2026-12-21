import json
import tempfile
import unittest
import wave
from pathlib import Path

import gymnasium as gym
import numpy as np

import worlds  # noqa: F401
from worlds.keysound import KEYS, LETTERS, distance, symbol
from worlds.keysound.listener import attempt

RATE = 48000


def click(key):
    """A short decaying tone whose pitch identifies the key."""
    t = np.arange(int(0.03 * RATE)) / RATE
    pitch = 700 + 260 * (LETTERS + " ").index(key)
    return 0.5 * np.sin(2 * np.pi * pitch * t) * np.exp(-t * 120)


def write_take(folder, parts):
    events, audio, at = [], np.zeros(RATE // 2), 0.5
    for part, text in parts.items():
        events.append({"t": at * 1000, "type": "part", "part": part})
        for key in text:
            events.append({"t": at * 1000, "type": "keydown", "key": key, "part": part})
            audio = np.concatenate([audio, click(key), np.zeros(int(0.17 * RATE))])
            at += 0.2
    audio += np.random.default_rng(0).normal(0, 0.002, len(audio))
    with wave.open(str(folder / "audio.wav"), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    (folder / "keys.json").write_text(json.dumps({"events": events}))


class KeysoundTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        write_take(
            self.folder,
            {
                "calibration": (LETTERS + " ") * 3,
                "sentences": "the quick brown fox jumps over the lazy dog",
                "random": "qzj xkv",
            },
        )
        self.env = gym.make("Whim/Keysound-v0", take=self.folder)

    def test_scores_the_submitted_keys_against_the_hidden_log(self):
        audio, info = self.env.reset(seed=1, options={"part": "random"})
        self.assertEqual(info["keys"], 7)
        self.assertNotIn("answer", info)
        self.assertEqual(audio.dtype, np.float32)
        _, reward, done, _, result = self.env.step("qzj xkw")
        self.assertTrue(done)
        self.assertAlmostEqual(reward, 6 / 7)
        self.assertEqual(result["errors"], 1)
        self.assertFalse(result["success"])
        with self.assertRaises(RuntimeError):
            self.env.step("qzj xkv")

    def test_rejects_keys_outside_the_alphabet(self):
        self.env.reset(seed=1)
        with self.assertRaises(ValueError):
            self.env.unwrapped.step("Hello!")

    def test_seed_selects_a_repeatable_window(self):
        options = {"part": "sentences", "keys": 10}
        first, _ = self.env.reset(seed=4, options=options)
        again, _ = self.env.reset(seed=4, options=options)
        np.testing.assert_array_equal(first, again)
        self.assertEqual(len(self.env.unwrapped.answer), 10)
        self.assertEqual(self.env.render().shape, (256, 960, 3))

    def test_listener_recovers_distinct_clicks_from_sound(self):
        for part in ("sentences", "random"):
            guess, result = attempt(self.env.unwrapped, 0, {"part": part})
            self.assertEqual(guess, self.env.unwrapped.answer)
            self.assertTrue(result["success"])

    def test_key_names_and_edit_distance(self):
        self.assertEqual(
            [symbol(k) for k in ("A", " ", "Backspace", "Shift")], ["a", " ", "<", "?"]
        )
        self.assertEqual(distance("kitten", "sitting"), 3)
        self.assertEqual(len(set(KEYS)), 29)


if __name__ == "__main__":
    unittest.main()


def test_the_typed_note_is_one_unlabelled_round_with_its_typos():
    from worlds.keysound import TAKES

    env = gym.make("Whim/Keysound-v0", take=TAKES / "note").unwrapped
    _, info = env.reset(seed=0)
    assert info["keys"] == 309 and "calibration" not in info
    assert 50 < info["samples"] / info["sample_rate"] < 56
    typed = env.answer
    assert typed.count("<") == 5 and "typibng" in typed and "lowerx<case" in typed
    assert typed.startswith("hi? this is a typing test") and typed.endswith("thank you")
    *_, verdict = env.step(typed.replace("<", "").replace("?", "").replace(" ", ""))
    assert not verdict["success"] and verdict["accuracy"] > 0.6
