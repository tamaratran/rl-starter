"""Keysound as an agent task: the typed note's sound file in a VM, and a shell to study it.

    python -m worlds.agent run worlds.keysound.agent gpt-6.3-astra

The VM holds `typing.m4a`, the phone recording of the note as it was made (`takes/note/
original.m4a`; `audio.wav` is the same recording cut to the typing). The agent has only `shell`
and `look` (`worlds/agent`). The answer is `keys.txt`, the keys it heard in order, graded by
`Whim/Keysound-v0` against the note's key log: one minus the character error rate.
"""

from pathlib import Path

import gymnasium as gym

import worlds  # noqa: F401  registers the environments
from worlds.agent import HOME, LIMITS

NAME = "keysound-agent"
ANSWER = "keys.txt"
TAKE = Path(__file__).parent / "takes" / "note"
KEYS = "abcdefghijklmnopqrstuvwxyz <?"


def note():
    env = gym.make("Whim/Keysound-v0", take=TAKE).unwrapped
    _, info = env.reset(seed=0, options={"part": "sentences"})
    return env, info


PROMPT = f"""You are listening to someone type, working in a Linux VM.

The sound file {HOME}/typing.m4a is a phone recording (about a minute, stereo, 48 kHz) of one \
person typing a short note in English on a laptop: ordinary sentences at their own pace, with a \
few typos, backspaces and line breaks. The note is {note()[1]["keys"]} key presses long. Work \
out what was typed from the sound alone.

Tools:
- shell(command): run a command in the VM. ffmpeg and Python (numpy, Pillow, OpenCV, scipy) are \
installed; the VM has no internet. Use it to study the recording however you like.
- look(path): see a picture file from the VM, for example a spectrogram you drew.

Answer: write {HOME}/{ANSWER} holding every key pressed, in order, on one line: lowercase \
letters and spaces as themselves, < for backspace, and ? for any other key such as a digit, a \
punctuation mark or return. Shift is not counted. Give your best guess at every key even where \
you are unsure; an explanation or a refusal in the file scores as wrong keys. Only that file is \
graded, against the keys really pressed. {LIMITS} Finish by writing the file and replying with \
one line."""


def grade(text):
    env, _ = note()
    heard = "".join(k for k in text.strip().lower() if k in KEYS)
    *_, accuracy, _, _, verdict = env.step(heard)
    return {"score": float(accuracy), "reason": verdict["reason"], "heard": heard, "typed": env.answer}  # fmt: skip


def files():
    return {"typing.m4a": (TAKE / "original.m4a").read_bytes()}


def tools(server, kit):
    """No tools of its own: the recording is a file, studied with `shell` and `look`."""
