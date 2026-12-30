"""Concert as an agent task: a shell in a VM, and one walk through the hall.

    python -m worlds.agent run worlds.concert3d.agent gpt-6.3-astra --round 0

Besides `shell` and `look` (`worlds/agent`), the agent has `view()`, the picture from where it
stands, and `walk(turn_deg, walk_m)`, one command in the hall. The hall runs outside the VM, so
where anyone stands never enters it. Every picture is also saved in the VM. `--round` (0 to 5)
picks which of the benchmark's six halls the attempt plays; it is read from `AGENT_ROUND`.

There is one walk and no way back, as in the benchmark: `LIMIT` commands and the hall's own
clock. The answer is `walk.json`, written by the tools after every command:
`{"commands": [[turn_deg, walk_m], ...], "seal": "..."}`. The seal is made with a key kept on this machine (`KEY`), so the
agent cannot swap in a walk it did not make. `grade` checks the seal and replays the commands
through `worlds.concert3d.replay`.
"""

import hashlib
import hmac
import json
import os
from pathlib import Path
from typing import Annotated

from PIL import Image
from pydantic import Field

from worlds.agent import HOME, LIMITS

from . import THROWN_OUT, Concert3D, replay
from .scene import HEIGHT, WIDTH

NAME = "concert-agent"
ANSWER = "walk.json"
SEEDS = range(6)  # the benchmark's halls
ROUND = int(os.environ.get("AGENT_ROUND", "0"))
LIMIT = 40  # commands, as in the benchmark
KEY = Path.home() / ".whimsical-bench" / "seal.key"


def hall(seed=SEEDS[ROUND]):
    env = Concert3D()
    frame, info = env.reset(seed=seed)
    return env, frame, info


START = hall()[2]
PROMPT = f"""You are standing at the back of a concert hall, looking at the stage over the \
crowd. Your friend is somewhere in the crowd, wearing a {START["friend"]} and holding a \
phone up. Walk to them: you have met when you stand within a metre of them. Nothing marks them \
but their clothes, and there is no map. Nearly everyone faces the stage.

You work in a Linux VM. Tools:
- shell(command): run a command in the VM. Python (numpy, Pillow, OpenCV, scipy) is installed; \
the VM has no internet. Use it to study the saved pictures however you like.
- look(path): see a picture file from the VM.
- view(): what you see right now, {WIDTH} by {HEIGHT} pixels. It costs no time in the hall.
- walk(turn_deg, walk_m): one command. It turns you on the spot (positive turns left, up to 180 \
degrees) and then walks you straight ahead up to 3 metres, and returns what you see afterwards, \
the seconds left and how many people you have walked into.

Every picture a tool returns is also saved in the VM, at {HOME}/views/NNN.png for the view after \
command NNN (000 is the start).

Rules of the hall: turning takes a second per 120 degrees and walking a second per 1.2 metres. \
Walking into someone stops you there and costs 1.5 seconds; they step back or aside if they \
have room. The crowd stands in tight groups with aisles between them. Walk into \
{THROWN_OUT} people and security throws you out: the walk ends there and scores 0. Every \
command costs at least half a second. You have one walk: at most {LIMIT} \
commands, a clock that starts at {START["remaining"]} s, and no way to undo a command or \
start again. The walk ends when you meet your friend, you are thrown out, the clock runs out or the \
commands are used.

Answer: {HOME}/{ANSWER} is the record of your walk. The walk tool rewrites it after every \
command and only that file is graded: you win if the walk in it meets your friend. Do not edit \
it; a changed or missing file scores 0. {LIMITS} Finish by replying with one line."""


def key():
    """The secret the seal is made with. It stays on this machine."""
    if not KEY.exists():
        KEY.parent.mkdir(parents=True, exist_ok=True)
        KEY.write_bytes(os.urandom(32))
    return KEY.read_bytes()


def seal(seed, commands):
    told = json.dumps([seed, commands]).encode()
    return hmac.new(key(), told, hashlib.sha256).hexdigest()


def record(commands, seed=SEEDS[ROUND]):
    """The answer file for a walk made in the hall."""
    return json.dumps({"commands": commands, "seal": seal(seed, commands)})


def grade(text):
    seed = SEEDS[ROUND]
    try:
        answer = json.loads(text)
        commands, given = answer["commands"], answer["seal"]
        made = hmac.compare_digest(str(given), seal(seed, commands))
    except (ValueError, KeyError, TypeError) as problem:
        return {"score": 0.0, "reason": f"invalid answer: {problem!r}"}
    if not made:
        return {
            "score": 0.0,
            "reason": "invalid answer: not the walk made in this hall",
        }
    info = replay(seed, commands)[1]
    reason = "call limit" if info["reason"] == "searching" else info["reason"]
    return {
        "score": float(info["success"]),
        "reason": reason,
        "commands": len(commands),
        "bumps": info["bumps"],
        "remaining": info["remaining"],
    }


def files():
    return {ANSWER: record([]).encode()}


def tools(server, kit):
    from mcp.types import TextContent

    env = Concert3D()
    picture = env.render
    env.render = lambda: None
    _, info = env.reset(seed=SEEDS[ROUND])
    sent = []
    now = {"info": info}
    # If this server is started again mid-attempt, carry on the same walk, not a new one.
    if kit.log.exists():
        for row in map(json.loads, kit.log.read_text().splitlines()):
            if row["tool"] == "walk" and env.reason == "searching":
                sent.append(row["given"])
                *_, now["info"] = env.step(sent[-1])

    def status():
        info = now["info"]
        text = f"{len(sent)} of {LIMIT} commands used; {info['remaining']} s left; "
        text += f"you have walked into {info['bumps']} of {THROWN_OUT} people."
        if info["reason"] != "searching":
            text += f" The walk is over: {info['reason']}."
        elif len(sent) >= LIMIT:
            text += " The walk is over: no commands left."
        return text

    def show(tool, given):
        image = Image.fromarray(picture())
        where = f"{HOME}/views/{len(sent):03d}.png"
        text = f"{status()} Saved in the VM at {where}"
        # Logged first, then sent: if the VM write fails, `view` sends the same walk again.
        kit.note(tool, given, text, image)
        kit.vm.files.write(f"{HOME}/{ANSWER}", record(sent).encode())
        kit.put(where, image)
        return [kit.shown(image), TextContent(type="text", text=text)]

    @server.tool(structured_output=False)
    def view():
        """What you see right now from where you stand. Costs no time in the hall."""
        kit.spend()
        return show("view", {})

    @server.tool(structured_output=False)
    def walk(
        turn_deg: Annotated[float, Field(ge=-180, le=180)],
        walk_m: Annotated[float, Field(ge=0, le=3)],
    ):
        """Turn on the spot (positive is left), then walk straight ahead. There is no undo."""
        kit.spend()
        if env.reason != "searching" or len(sent) >= LIMIT:
            raise ValueError(status())
        sent.append([turn_deg, walk_m])
        *_, now["info"] = env.step(sent[-1])
        return show("walk", sent[-1])
