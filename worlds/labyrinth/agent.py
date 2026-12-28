"""Labyrinth as an agent task: a shell in a VM, and one wooden board to tilt.

    python -m worlds.agent run worlds.labyrinth.agent gpt-6.3-astra --round 3

The board is the 8x6 maze of `Whim/Labyrinth-v0`; `--round N` picks which of the six benchmark
boards is played (`AGENT_ROUND`, see `worlds/agent`). Besides `shell` and `look`, the agent has
`board()`, which shows the board as it stands, and `tilt(tilt_right, tilt_toward,
seconds)`, which holds one tilt on the real board and shows it afterwards. There is one board
and no way back: at most `TILTS` commands and 60 seconds of rolling, as in the benchmark. Every
picture is also saved in the VM. The board rolls outside the VM.

The answer is `board.json`, which the tools write after every command:
`{"board": n, "commands": [[tilt_right, tilt_toward, seconds], ...], "stamp": "..."}`. `grade`
rolls those commands again on the round's board and scores 1 if the marble reached the goal. The stamp
is made with a key kept on this machine, so a file the agent wrote itself scores 0.
"""

import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path
from typing import Annotated

from PIL import Image
from pydantic import Field

from worlds.agent import HOME, LIMITS

from . import LONG, SHORT, Labyrinth, replay

NAME = "labyrinth-agent"
ANSWER = "board.json"
TILTS = 40  # commands per board, as in worlds/bench/extra.py
BOARDS = 6  # the benchmark plays seeds 0 to 5
KEY = Path.home() / ".whimsical-bench" / "labyrinth.key"

# The first paragraph is the benchmark's own description of the board (`BOARD_GOAL`).
PROMPT = f"""You are playing a wooden marble labyrinth. The picture shows the board from your \
seat: the steel marble, the walls, the black holes, and the goal, which is the hole with the \
green ring. You tilt the board and the marble rolls downhill. Each command holds one tilt for \
some seconds: tilt_right from -1 (left side down, marble rolls left) to 1 (right side down, \
marble rolls right), tilt_toward from -1 (far side down, marble rolls away from you, up the \
picture) to 1 (near side down, marble rolls toward you, down the picture), and seconds from \
{SHORT} to {LONG}. The marble keeps its speed between commands and bounces a little off walls. \
You win when the marble drops into the goal; you lose if it drops into a black hole.

You are working in a Linux VM. Tools:
- shell(command): run a command in the VM. Python (numpy, Pillow, OpenCV, scipy) is installed; \
the VM has no internet. Use it to study the pictures however you like.
- look(path): see a picture file from the VM.
- board(): see the board as it stands now. It costs no command and the marble does not move.
- tilt(tilt_right, tilt_toward, seconds): hold one tilt on the board, then see it. It tells you \
how many commands and seconds are left.
Every picture board() and tilt() return is also saved in the VM, under {HOME}/views.

There is one real board and nothing can be taken back or tried twice. You have at most {TILTS} \
tilt commands and 60 seconds of rolling; the clock runs only while a tilt is held. The round \
ends when the marble drops into the goal or a black hole, or the commands or the clock run out.

Answer: every tilt writes the record of your commands to {HOME}/{ANSWER}. Only that file is \
graded, by rolling its commands again. Leave it as it is: a changed or missing file scores 0. \
{LIMITS} Finish by replying with one line."""


def stamp(board, commands):
    """A signature only this machine can make, so the record cannot be written in the VM."""
    if not KEY.exists():
        KEY.parent.mkdir(parents=True, exist_ok=True)
        try:  # made once, for this user alone
            with os.fdopen(
                os.open(KEY, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
            ) as file:
                file.write(secrets.token_hex(32))
        except FileExistsError:
            pass
    text = json.dumps([board, commands]).encode()
    return hmac.new(KEY.read_text().encode(), text, hashlib.sha256).hexdigest()


def record(board, commands):
    """The answer file for these commands on this board."""
    return json.dumps(
        {"board": board, "commands": commands, "stamp": stamp(board, commands)}
    )


def chosen():
    """The board this attempt plays: the round the harness was started with."""
    board = int(os.environ.get("AGENT_ROUND", "0"))
    if board not in range(BOARDS):
        raise ValueError(f"Rounds are 0 to {BOARDS - 1}")
    return board


def grade(text):
    try:
        answer = json.loads(text)
        board, commands, mark = answer["board"], answer["commands"], answer["stamp"]
        if board != chosen() or not isinstance(board, int) or isinstance(board, bool):
            raise ValueError("not this round's board")
        if not isinstance(commands, list) or len(commands) > TILTS:
            raise ValueError(f"at most {TILTS} commands")
        if not isinstance(mark, str) or not hmac.compare_digest(
            mark, stamp(board, commands)
        ):
            raise ValueError("the record is not the one the board wrote")
        _, info = replay(board, commands)
    except (ValueError, KeyError, TypeError) as problem:
        return {"score": 0.0, "reason": f"invalid answer: {problem}"}
    reason = info["reason"]
    if reason == "rolling":
        reason = "ran out of commands" if len(commands) == TILTS else "stopped tilting"
    return {"score": float(info["success"]), "reason": reason, "board": board}


def files():
    return {}


def tools(server, kit):
    from mcp.types import TextContent

    seed = chosen()
    env = Labyrinth()
    picture = env.render
    env.render = lambda: None
    env.reset(seed=seed)
    sent = []
    # If Codex starts this server again, the board carries on from the saved calls.
    if kit.log.exists():
        rows = [json.loads(row) for row in kit.log.read_text().splitlines()]
        kit.count = len(rows)
        for row in rows:
            if row["tool"] == "tilt":
                sent.append(row["given"])
                env.step(row["given"])

    def left():
        over = env.reason if env.reason != "rolling" else "ran out of commands"
        if env.reason != "rolling" or len(sent) == TILTS:
            return f"The round is over: {over}."
        return (
            f"{TILTS - len(sent)} commands and {env.info()['seconds_left']} seconds left. "
            f"Your commands so far, as [tilt_right, tilt_toward, seconds]: {json.dumps(sent)}"
        )

    def show(tool, given):
        image = Image.fromarray(picture())
        where = f"{HOME}/views/{len(sent):02d}.png"
        text = f"{left()}\nSaved in the VM at {where}"
        # Saved here first, so a tilt is never lost if the VM write fails.
        kit.note(tool, given, text, image)
        if sent:
            kit.vm.files.write(f"{HOME}/{ANSWER}", record(seed, sent))
        kit.put(where, image)
        return [kit.shown(image), TextContent(type="text", text=text)]

    @server.tool(structured_output=False)
    def board():
        """See the board as it stands now. Costs no command; the marble does not move."""
        kit.spend()
        return show("board", {})

    @server.tool(structured_output=False)
    def tilt(
        tilt_right: Annotated[float, Field(ge=-1, le=1)],
        tilt_toward: Annotated[float, Field(ge=-1, le=1)],
        seconds: Annotated[float, Field(ge=SHORT, le=LONG)],
    ):
        """Hold one tilt on the board for some seconds, then see the board."""
        kit.spend()
        if env.reason != "rolling" or len(sent) == TILTS:
            raise ValueError(left())
        given = [round(tilt_right, 3), round(tilt_toward, 3), round(seconds, 3)]
        env.step(given)
        sent.append(given)
        return show("tilt", given)
