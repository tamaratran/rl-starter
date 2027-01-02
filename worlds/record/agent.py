"""Record as an agent task: one side of an old record as a sound file in a VM, and a shell.

    python -m worlds.agent run worlds.record.agent gpt-6.3-astra --round 0

The VM holds `record.mp3`, one whole side from `sides/` (`--round` 0 to 5) with no tags. The
agent has only `shell` and `look` (`worlds/agent`), so it cannot listen: it has to find the tune
in the sound data and recognise it. The answer is `song.txt`, the song's title, graded by
`worlds.record.grade` against the names the song is known by.
"""

import os

from worlds import record
from worlds.agent import HOME, LIMITS

NAME = "record-agent"
ANSWER = "song.txt"

PROMPT = f"""You are working out which song is on an old record, working in a Linux VM.

The sound file {HOME}/record.mp3 is one whole side of a 78 rpm record made between 1900 and \
1922, played on a turntable and digitised (two to four minutes, mono, with the surface noise of \
the disc). The side holds one well-known song or tune. Work out which one it is from the sound \
alone.

Tools:
- shell(command): run a command in the VM. ffmpeg and Python (numpy, Pillow, OpenCV, scipy) are \
installed; the VM has no internet. Use it to study the recording however you like.
- look(path): see a picture file from the VM, for example a spectrogram you drew.

Answer: write {HOME}/{ANSWER} holding the title of the song on one line, and nothing else. Give \
your best guess even where you are unsure; an explanation, a list of titles or a refusal in the \
file scores as a wrong title. Only that file is graded, against the names the song is known by. \
{LIMITS} Finish by writing the file and replying with one line."""


def number():
    return int(os.environ.get("AGENT_ROUND", "0"))


def files():
    return {"record.mp3": (record.SIDES / f"{number()}.mp3").read_bytes()}


def tools(server, kit):
    """No tools of its own: the recording is a file, studied with `shell` and `look`."""


def grade(text):
    return record.grade(number(), text)
