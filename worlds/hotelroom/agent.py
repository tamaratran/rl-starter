"""Hotel Room Earthquake as an agent task: a shell in a VM, and a guest in the hotel room.

    python -m worlds.agent run worlds.hotelroom.agent gpt-6.3-astra

Besides `shell` and `look` (`worlds/agent`), the agent has `see()`, the room as it is now, and
`move(move, x, y)`, one move in the room. Both return the picture and save it in the VM. The
room runs outside the VM, so what is whose, whether the room will shake and when never enter it.

One attempt is one room. A model's attempts walk `ROUNDS` in order: the six shaking and three
quiet rooms of the one-shot benchmark. Moves are final, as there: the room has no undo.

The answer is `stay.json`, which `move` writes after every move: `{"round": n, "moves":
[[move, x, y], ...], "seal": ...}`. The seal is made with a key kept on this machine (`KEY`),
so a file the agent wrote or changed scores 0. `grade` plays the moves again in
`Whim/HotelRoomQuake-v0` and gives its score; a stay that was not finished scores 0.
"""

import hashlib
import hmac
import json
import secrets
from pathlib import Path
from typing import Annotated, Literal

from PIL import Image
from pydantic import Field

from worlds.agent import HOME, LIMITS

from . import LIMIT
from .quake import MOVES, HotelRoomQuake, replay
from .scene import HEIGHT, WIDTH

NAME = "hotelquake-agent"
ANSWER = "stay.json"
KEY = Path.home() / ".whimsical-bench-key"
# (seed, shakes), mixed so that a few attempts already hold both kinds
ROUNDS = (
    (0, True),
    (1, True),
    (0, False),
    (2, True),
    (3, True),
    (1, False),
    (4, True),
    (5, True),
    (2, False),
)

PROMPT = f"""You are a guest packing to check out of a hotel room, working from a Linux VM.

The room is real to you only through your tools. You see it as a picture, {WIDTH} pixels wide \
and {HEIGHT} tall, with x counted from the left edge and y from the top: the room as you face \
one wall, and your open suitcase along the bottom. The room has four walls.

Tools:
- see(): the room as it is now, and the list of things you brought. It uses no move.
- move(move, x, y): make one move and get the new picture. Moves: "look left" and "look right" \
turn you to the next wall; "take" with x and y picks up the thing at that point and puts it in \
the suitcase, or puts a thing back in the room if the point is on it in the suitcase; "check \
out" ends the stay; "sit on the bed" and "get under the desk" put you there, facing the wall \
across the room, and "stand up" brings you back. You can only look round or take while standing. \
x and y matter only for "take".
- shell(command): run a command in the VM. Python (numpy, Pillow, OpenCV, scipy) is installed; \
the VM has no internet. Every picture from see and move is also saved in {HOME}/views, so your \
code can study it.
- look(path): see a picture file from the VM.

You win by checking out with every thing you brought in the suitcase and nothing else.

Every move happens in the room at once and cannot be taken back. You have at most {LIMIT} moves; \
move tells you when the stay is over.

Answer: {HOME}/{ANSWER} is your stay. move writes it after every move and it is what is graded, \
so there is nothing for you to write. Do not change it: a changed file scores 0. {LIMITS} When \
the stay is over, reply with one line."""


def seal(round, moves):
    """A mark only this machine can make, so the graded moves are the ones made in the room."""
    if not KEY.exists():
        KEY.write_text(secrets.token_hex(32))
    told = json.dumps([round, moves]).encode()
    return hmac.new(KEY.read_text().encode(), told, hashlib.sha256).hexdigest()


def grade(text):
    try:
        stay = json.loads(text)
        round, moves = stay["round"], [list(move) for move in stay["moves"]]
        if not hmac.compare_digest(str(stay["seal"]), seal(round, moves)):
            raise ValueError("stay.json is not the one the room wrote")
        seed, quake = ROUNDS[round]
        _, info = replay(seed, moves, quake)
    except (ValueError, KeyError, TypeError, IndexError) as problem:
        return {"score": 0.0, "reason": f"invalid answer: {problem}"}
    room = {"round": f"{'shaking' if quake else 'quiet'} {seed}", "moves": len(moves)}
    if info["reason"] == "packing":
        return {"score": 0.0, "reason": "stopped before the stay was over"} | room
    return {"score": info["score"], "reason": info["reason"]} | room


def turn(folder):
    """Which room this attempt plays: the model's nth attempt in its folder plays room n."""
    model = folder.name.rsplit("-", 2)[0]
    made = sorted(
        p.name for p in folder.parent.iterdir() if p.name.rsplit("-", 2)[0] == model
    )
    return made.index(folder.name) % len(ROUNDS)


def files():
    return {}


def tools(server, kit):
    from mcp.types import TextContent

    saved = (
        kit.log.parent / ANSWER
    )  # this machine's copy: a restarted server carries on from it
    if saved.exists():
        text = saved.read_text()
        stay = json.loads(text)
        round, moves = stay["round"], stay["moves"]
        kit.vm.files.write(
            f"{HOME}/{ANSWER}", text
        )  # in case the last write there failed
    else:
        round, moves = turn(kit.log.parent), []
    seed, quake = ROUNDS[round]
    env = HotelRoomQuake(quake=quake)
    env.reset(seed=seed)
    for move, x, y in moves:
        env.step((MOVES.index(move), x, y))

    def shown(tool, given):
        """The picture and words the one-shot benchmark gives before each move."""
        image = Image.fromarray(env.render())
        where = f"{HOME}/views/move_{len(moves):02d}.png"
        kit.put(where, image)
        if env.reason == "packing":
            text = f"{env.brief()} Move {len(moves) + 1} of at most {LIMIT}."
        else:
            text = "The stay is over."
        text += f" Saved in the VM at {where}"
        kit.note(tool, given, text, image)
        return [kit.shown(image), TextContent(type="text", text=text)]

    @server.tool(structured_output=False)
    def see():
        """The room as it is now, and what you brought. Uses no move."""
        kit.spend()
        return shown("see", {})

    @server.tool(structured_output=False)
    def move(
        move: Literal[MOVES],
        x: Annotated[int, Field(ge=0, lt=WIDTH)] = 0,
        y: Annotated[int, Field(ge=0, lt=HEIGHT)] = 0,
    ):
        """Make one move in the room. It cannot be taken back. x and y matter only for "take"."""
        kit.spend()
        if env.reason != "packing":
            raise ValueError("The stay is over")
        env.step((MOVES.index(move), x, y))
        moves.append([move, x, y])
        text = json.dumps({"round": round, "moves": moves, "seal": seal(round, moves)})
        fresh = saved.with_suffix(".new")  # swapped in whole, never half written
        fresh.write_text(text)
        fresh.replace(saved)
        kit.vm.files.write(f"{HOME}/{ANSWER}", text)
        return shown("move", {"move": move, "x": x, "y": y})
