# Keysound

Hear a stretch of typing and name every key pressed. The observation is the microphone audio. The reward is one minus the character error rate against the hidden key log, and 90% wins. `info["calibration"]` holds labelled clicks from the same keyboard.

![The reference listener names each key as it hears it](preview.gif)

Record your own take in the browser. The page logs keys only inside its own text box.

```sh
uv run --frozen --extra players python -m worlds.keysound.record
```

Or build takes from the public [Keystroke-Datasets](https://github.com/JBFH-Dev/Keystroke-Datasets) recordings, which hold 25 isolated presses per key. Fifteen presses per letter become the calibration and the rest are spliced into a pangram and a random-letter stretch.

```sh
git clone --depth 1 https://github.com/JBFH-Dev/Keystroke-Datasets
uv run --frozen python -m worlds.keysound.public Keystroke-Datasets/MBPWavs recordings/keysound/phone
```

```python
env = gym.make("Whim/Keysound-v0", take="recordings/keysound/phone", max_seconds=60)
guess, verdict = attempt(env.unwrapped, 0, {"part": "sentences"})  # worlds.keysound.listener
```

The [reference listener](listener.py) labels each click by its nearest calibration clicks. On 70 spliced keys it recovers 63% (pangram) and 61% (random letters) from the phone recording, and 61% and 49% from the Zoom recording.

## A real typed note

[`takes/note`](takes/note) is 54 seconds of one person typing a note on a laptop at their own pace, recorded on a phone: sentences, a stretch of gibberish, six typos and five backspaces. The whole recording is one round of 309 keys with no labelled clicks.

```python
from worlds.keysound import TAKES
env = gym.make("Whim/Keysound-v0", take=TAKES / "note")
```

The key log was read from a screen recording of the note and lined up with the sound, so it holds every key that showed on screen, in order. Shift is not logged. One typo was fixed by autocorrect, so the log differs from the finished note there. About two thirds of the keys are timed to their click; the rest, mostly spaces and returns, are placed between their neighbours. The score uses only the order.
