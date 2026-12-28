"""Spacewalk as an agent task: a shell in a VM, and one real walk outside the station.

    python -m worlds.agent run worlds.spacewalk3d.agent gpt-6.3-astra --round 0

Besides `shell` and `look` (`worlds/agent`), the agent has `view()`, the helmet picture as it is
now, and `fly(moves)`, which makes 1 to 8 moves and returns the next picture. Every picture is
also saved in the VM. The walk runs outside the VM, so where the failed panel is, the seed and
the station's shape never enter it.

It is one walk with no second try: `fly` is the walk. After every `fly` the tool itself writes
the answer, `walk.json`: `{"moves": [...], "seal": "..."}`. The seal is made with a key kept on
this machine, so a file the agent wrote or changed scores 0. `grade` plays the moves again with
`replay` and scores 1 only for "back inside", like the benchmark (`worlds.bench.extra.spacewalk3d`).

The six walks are the benchmark's seeds 0 to 5: `--round N` flies seed N. The harness passes it
as `AGENT_ROUND`, to the tools and to `grade`, and it never enters the VM.
"""

import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path
from typing import Annotated, Literal

from PIL import Image
from pydantic import Field

from worlds.agent import HOME, LIMITS

from . import MOVES, OXYGEN, Spacewalk3D, replay

NAME = "spacewalk-agent"
ANSWER = "walk.json"
SEEDS = 6
LOOKS, BURST = 40, 8  # as in the benchmark: 40 pictures, up to 8 moves before each
KEY = Path.home() / ".whimsical-bench" / "agent.key"

PROMPT = f"""You are an astronaut on a spacewalk, working from a Linux VM.

You are floating just outside the airlock of a space station. One panel somewhere on the \
station has failed: it is the amber square with a black cross, and the other panels are grey. \
The airlock is the dark hatch with a green ring, and your tether is clipped beside it. Find the \
amber panel, repair it, then return and latch to the airlock before the oxygen runs out.

Tools:
- view(): the picture through your helmet as it is now. It costs no oxygen and changes nothing.
- fly(moves): make 1 to {BURST} moves, in order, then get the new picture. You may call it \
{LOOKS} times. This is the real walk: a move cannot be taken back and there is no second try.
- shell(command): run a command in the VM. Python (numpy, Pillow, OpenCV, scipy) is installed; \
the VM has no internet. Every picture you are shown is also saved in {HOME}/views, so your code \
can read it.
- look(path): see a picture file from the VM.

The line at the bottom of each picture shows your oxygen, how much tether is paid out, your \
speed and whether the fault is repaired.

Moves: {", ".join(f'"{move}"' for move in MOVES)}.
Every move takes two seconds and one unit of oxygen out of {OXYGEN}. "turn left" and \
"turn right" turn you 30 degrees; "look up" and "look down" tip your view 15 degrees. Each \
"thrust" adds 0.2 m/s in that direction as you are facing now, and nothing slows you down \
except thrusting the other way. "coast" waits. "repair" works within about 2 m of the amber \
panel and "latch" within about 2 m of the airlock, both only below 0.3 m/s. Touching the \
station faster than 0.6 m/s ends the walk; slower, you just bump. The tether stops you at its \
full length.

Answer: fly writes {HOME}/{ANSWER} itself after every call. It is the record of your walk and \
the only thing graded: you win if you repaired the panel and latched to the airlock. Do not \
write or change that file; one that fly did not write scores 0. {LIMITS} When the walk is \
over, reply with one line."""


def key():
    """The key that seals a walk, made once and kept on this machine, outside the repository."""
    if not KEY.exists():
        KEY.parent.mkdir(parents=True, exist_ok=True)
        fresh = KEY.with_suffix(f".{os.getpid()}")
        fresh.touch(mode=0o600)
        fresh.write_bytes(secrets.token_bytes(32))
        fresh.replace(KEY)  # whole or not at all: a half-made key is never used
    return KEY.read_bytes()


def seal(seed, moves):
    return hmac.new(
        key(), json.dumps([seed, moves]).encode(), hashlib.sha256
    ).hexdigest()


def sealed(seed, moves):
    """The answer file for a walk."""
    return json.dumps({"moves": moves, "seal": seal(seed, moves)})


def chosen():
    """The walk this attempt flies: the harness's round."""
    seed = int(os.environ.get("AGENT_ROUND", "0"))
    if seed not in range(SEEDS):
        raise ValueError(f"Spacewalk has rounds 0 to {SEEDS - 1}")
    return seed


def grade(text):
    seed = chosen()
    try:
        answer = json.loads(text)
        moves, mark = answer["moves"], answer["seal"]
        if not isinstance(moves, list) or any(move not in MOVES for move in moves):
            raise ValueError("moves must be a list of move names")
        if not isinstance(mark, str) or not hmac.compare_digest(
            mark, seal(seed, moves)
        ):
            raise ValueError("not the walk that was flown")
    except (ValueError, KeyError, TypeError) as problem:
        return {"score": 0.0, "reason": f"invalid answer: {problem}"}
    _, info = replay(seed, moves)
    return {"score": float(info["success"]), "reason": info["reason"], "seed": seed} | {
        "moves": len(moves),
        "repaired": info["repaired"],
    }


def files():
    return {}


def tools(server, kit):
    from mcp.types import TextContent

    seed = chosen()
    env = Spacewalk3D()
    picture = env.render
    env.render = lambda: None
    env.reset(seed=seed)
    walk = {"moves": [], "looks": 0}

    def show(tool, given, text):
        image = Image.fromarray(picture())
        where = f"{HOME}/views/{len(walk['moves']):03d}.png"
        kit.put(where, image)
        text = f"{text} Saved in the VM at {where}"
        kit.note(tool, given, text, image)
        return [kit.shown(image), TextContent(type="text", text=text)]

    @server.tool(structured_output=False)
    def view():
        """The picture through your helmet as it is now. Costs no oxygen."""
        kit.spend()
        return show("view", {}, f"{len(walk['moves'])} moves made.")

    @server.tool(structured_output=False)
    def fly(
        moves: Annotated[list[Literal[MOVES]], Field(min_length=1, max_length=BURST)],
    ):
        """Make 1 to 8 moves in order, then see the new picture. A move cannot be taken back."""
        kit.spend()
        if env.reason != "on the walk":
            raise ValueError("The walk is over")
        if walk["looks"] >= LOOKS:
            raise ValueError(f"All {LOOKS} fly calls are used")
        walk["looks"] += 1
        for move in moves:
            walk["moves"].append(move)
            _, _, done, _, _ = env.step(MOVES.index(move))
            if done:
                break
        record = sealed(seed, walk["moves"])
        kit.vm.files.write(f"{HOME}/{ANSWER}", record)
        (kit.log.parent / "flown.json").write_text(
            json.dumps({"seed": seed} | json.loads(record))
        )
        text = (
            f"{len(walk['moves'])} moves made, {LOOKS - walk['looks']} fly calls left."
        )
        if env.reason != "on the walk":
            text += " The walk is over."
        return show("fly", {"moves": moves}, text)
