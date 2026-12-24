"""Cottage Bowl 3D as an agent task: a shell in a VM, and one shift in the kitchen.

    KITCHEN=0 python -m worlds.agent run worlds.cottagebowl3d.agent gpt-6.3-astra

`KITCHEN` (0 to 5, default 0) picks one of the benchmark's six kitchens. Besides `shell` and
`look` (`worlds/agent`), the agent has `see()`, the kitchen as it stands, and `move(move, x, y)`,
one real move of the shift. Both return the picture and save it in the VM. The kitchen runs
outside the VM and there is one shift: every move counts toward the 200, and nothing is undone.

The answer is `shift.json`: `{"moves": [[move, x, y], ...], "receipt": "..."}`. `move` writes it
in the VM after every move, so the agent only has to leave it alone. The receipt is a signature
of the moves under a key made from what the kitchen hides, which never enters the VM, so a list
of moves that was not played in the kitchen does not pass. `grade` plays the moves again and
gives the kitchen's own verdict: 1 if the bell was rung with both bowls right, else 0.
"""

import hashlib
import hmac
import json
import os
from typing import Annotated, Literal

import numpy as np
from PIL import Image
from pydantic import Field

from worlds.agent import HOME, LIMITS
from worlds.bench.extra import KITCHEN_GOAL

from . import LIMIT, MOVES, CottageBowl3D, replay
from .scene import HEIGHT, WIDTH

NAME = "cottagebowl3d-agent"
ANSWER = "shift.json"
SEEDS = range(6)  # the benchmark's six kitchens
SEED = SEEDS[int(os.environ.get("KITCHEN", "0"))]


def kitchen(seed=SEED):
    env = CottageBowl3D()
    frame, info = env.reset(seed=seed)
    return env, frame, info


PROMPT = f"""{KITCHEN_GOAL.format(**kitchen()[2])}

You work from a Linux VM. The kitchen is not in the VM: you see it and act in it only through \
the tools below.

Tools:
- shell(command): run a command in the VM. Python (numpy, Pillow, OpenCV, scipy) is installed; \
the VM has no internet. Use it to study the pictures however you like.
- look(path): see a picture file from the VM.
- see(): the kitchen as it is now. It costs no move and no time passes in the kitchen.
- move(move, x, y): make one move. move is one of {", ".join(f'"{m}"' for m in MOVES)}; x and y \
matter only for "use". It returns the picture after the move.

Every picture see and move return is also saved in the VM, at {HOME}/views/NNN.png where NNN \
is the number of moves made so far; {HOME}/views/000.png, the kitchen before your first move, \
is already there.

There is one shift, of at most {LIMIT} moves. Every move is real and none can be taken back. \
The shift ends when you use the bell or after move {LIMIT}.

Answer: your moves are written to {HOME}/{ANSWER} after each one, with a receipt that only \
matches the moves you really made. Only that file is graded, by playing the moves again. Do \
not change it: a changed or missing file scores 0. {LIMITS} Finish by replying with one line."""


def receipt(seed, moves):
    """A signature of the moves, under a key made from what this kitchen hides."""
    env = kitchen(seed)[0]
    hidden = json.dumps([seed, env.recipes, env.watery, env.slots, env.view, env.place])
    key = hashlib.sha256(hidden.encode()).digest()
    return hmac.new(key, json.dumps(moves).encode(), hashlib.sha256).hexdigest()


def played(text):
    """The kitchen and the moves an answer file holds, if its receipt is real."""
    answer = json.loads(text)
    moves, given = answer["moves"], answer["receipt"]
    if not isinstance(moves, list) or not isinstance(given, str) or len(moves) > LIMIT:
        raise ValueError(f"{ANSWER} needs up to {LIMIT} moves and their receipt")
    for row in moves:
        fine = isinstance(row, list) and len(row) == 3 and row[0] in MOVES
        if not fine or type(row[1]) is not int or type(row[2]) is not int:
            raise ValueError('every move is ["move", x, y]')
        if not (0 <= row[1] < WIDTH and 0 <= row[2] < HEIGHT):
            raise ValueError("a point outside the picture")
    for seed in SEEDS:
        if hmac.compare_digest(given, receipt(seed, moves)):
            return seed, moves
    raise ValueError("the receipt does not match the moves")


def grade(text):
    try:
        seed, moves = played(text)
    except (ValueError, KeyError, TypeError) as problem:
        return {"score": 0.0, "reason": f"invalid answer: {problem}"}
    info = replay(seed, moves)[1]
    reason = "never rang the bell" if info["reason"] == "cooking" else info["reason"]
    return {
        "score": float(info["success"]),
        "reason": reason,
        "kitchen": seed,
        "moves": len(moves),
    }


def files():
    import io

    data = io.BytesIO()
    Image.fromarray(kitchen()[1]).save(data, "PNG")
    return {"views/000.png": data.getvalue()}


def started(vm):
    """Which kitchen the VM was set up for, and the moves already made in it.

    This server is started by Codex and is not passed `KITCHEN`, so it tells the kitchen from
    the VM: the receipt in `shift.json` if a shift is under way, else the first picture.
    """
    import io

    try:
        return played(vm.files.read(f"{HOME}/{ANSWER}"))
    except Exception:  # no moves yet
        first = bytes(vm.files.read(f"{HOME}/views/000.png", format="bytes"))
        first = np.asarray(Image.open(io.BytesIO(first)).convert("RGB"))
    for seed in SEEDS:
        if np.array_equal(first, kitchen(seed)[1]):
            return seed, []
    raise ValueError("views/000.png is not the first picture of any kitchen")


def tools(server, kit):
    from mcp.types import TextContent

    seed, old = started(kit.vm)
    env, frame, _ = kitchen(seed)
    moves = []
    for name, x, y in old:
        frame = env.step((MOVES.index(name), x, y))[0]
        moves.append([name, x, y])
    now = {"frame": frame}

    def shown(tool, given):
        image = Image.fromarray(now["frame"])
        where = f"{HOME}/views/{len(moves):03d}.png"
        kit.put(where, image)
        over = env.reason != "cooking"
        text = (
            f"{len(moves)} of at most {LIMIT} moves made. "
            + ("The shift is over. " if over else "")
            + f"Saved in the VM at {where}"
        )
        kit.note(tool, given, text, image)
        return [kit.shown(image), TextContent(type="text", text=text)]

    @server.tool(structured_output=False)
    def see():
        """The kitchen as it is now, from where you stand. Costs no move."""
        kit.spend()
        return shown("see", {})

    @server.tool(structured_output=False)
    def move(
        move: Literal[MOVES],
        x: Annotated[int, Field(ge=0, lt=WIDTH)] = 0,
        y: Annotated[int, Field(ge=0, lt=HEIGHT)] = 0,
    ):
        """Make one move in the kitchen; x and y matter only for "use". It cannot be undone."""
        kit.spend()
        if env.reason != "cooking":
            raise ValueError("The shift is over")
        now["frame"] = env.step((MOVES.index(move), x, y))[0]
        moves.append([move, x, y])
        answer = {"moves": moves, "receipt": receipt(seed, moves)}
        kit.vm.files.write(f"{HOME}/{ANSWER}", json.dumps(answer))
        return shown("move", {"move": move, "x": x, "y": y})
