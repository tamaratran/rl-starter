"""Mirror as an agent task: a shell in a VM that holds the photographs, and hands on the cubes.

    python -m worlds.agent run worlds.mirror.agent gpt-6.3-astra

There are three cubes, mixed by 2, 6 and 25 turns: the first scramble of each column of the
benchmark. The VM holds the photographs of each as it starts, `cube1.png` to `cube3.png`. Besides
`shell` and `look` (`worlds/agent`), the agent has `turn(cube, turns)`: it turns the real cube,
returns the new photographs and saves them in the VM. The cubes are kept outside the VM, so
their scrambles never enter it. Turns are never taken back, and each cube stops after `LIMIT`.

The answer is `turns.json`: `{"cubes": [[turn, ...], [turn, ...], [turn, ...]], "seal": "..."}`,
every turn made on each cube in order. `turn` writes it after each call, so the agent has nothing
to write. The seal is made with a key kept on this machine (`KEY`), so a file the agent wrote or
changed scores 0. `grade` checks the seal, replays each list on its scramble
(`worlds.mirror.replay`) and scores the share of cubes that end as the smooth block.
"""

import hashlib
import hmac
import io
import json
import os
from pathlib import Path

from PIL import Image

from worlds.agent import HOME, LIMITS

from . import LIMIT, NAMES, Mirror, replay

NAME = "mirror-agent"
ANSWER = "turns.json"
DEPTHS = (2, 6, 25)
SEED = 0
KEY = Path.home() / ".whimsical-bench" / "seal.key"

PROMPT = f"""You are solving Mirror cubes, working in a Linux VM.

A Mirror cube is a 3x3x3 twisty puzzle whose 26 pieces all carry the same silver foil and are \
all different sizes. Solved, it is a smooth rectangular block with every face flat. Mixed, \
pieces stick out. The layers turn about the same centre as on an ordinary cube, which is not \
the middle of the block.

There are {len(DEPTHS)} cubes on a table, numbered from 1 and mixed by \
{", ".join(map(str, DEPTHS[:-1]))} and {DEPTHS[-1]} random turns. Solve as many as you can: make each the smooth block \
again.

Photographs of each cube as it is now are in the VM at {HOME}/cube1.png to \
{HOME}/cube{len(DEPTHS)}.png. Each file holds two photographs side by side. The left one shows \
the cube's top (U), front (F, on the left) and right (R). For the right one the cube was picked \
up and turned over, so it shows the bottom (D) on top, the left side (L) on the left and the \
back (B) on the right.

Tools:
- shell(command): run a command in the VM. Python (numpy, Pillow, OpenCV, scipy) is installed; \
the VM has no internet. Use it to study the photographs however you like.
- look(path): see a picture file from the VM.
- turn(cube, turns): turn the real cube. `turns` is 1 to {LIMIT} turns separated by spaces, \
made in order. It returns new photographs of that cube and saves them in the VM so your code \
can read them.

Turns are named as seen in the left photograph: {" ".join(NAMES)}. A letter alone turns that \
outer layer a quarter clockwise as seen looking straight at it, ' is counter-clockwise, 2 is a \
half turn. Turns never move the puzzle as a whole.

Every turn is real: there is no undo and no practice cube. Each cube takes at most {LIMIT} \
turns, and stops as soon as it is solved.

Answer: {HOME}/{ANSWER} holds {{"cubes": [[turn, ...], ...], "seal": "..."}}, every turn made \
on each cube in order. The turn tool writes and seals it after each call; leave it as it is. \
Only that file is graded: its turns are made again on each mixed cube, and your score is the \
share of cubes that end solved. A missing, malformed or changed file scores 0. {LIMITS} Finish by replying with one line."""


def key():
    """The secret the seal is made with. It stays on this machine, outside the repository."""
    if not KEY.exists():
        KEY.parent.mkdir(parents=True, exist_ok=True)
        fresh = KEY.with_suffix(".new")  # written whole, then moved into place
        fresh.touch(mode=0o600)
        fresh.write_bytes(os.urandom(32))
        fresh.replace(KEY)
    return KEY.read_bytes()


def seal(cubes):
    told = json.dumps([SEED, DEPTHS, cubes]).encode()
    return hmac.new(key(), told, hashlib.sha256).hexdigest()


def record(cubes):
    """The answer file for the turns made on the cubes."""
    return json.dumps({"cubes": cubes, "seal": seal(cubes)})


def grade(text):
    try:
        answer = json.loads(text)
        cubes, given = answer["cubes"], answer["seal"]
        if type(cubes) is not list or [type(turns) for turns in cubes] != [list] * len(
            DEPTHS
        ):
            raise ValueError(f"{ANSWER} needs {len(DEPTHS)} lists of turns")
        plans = [[NAMES.index(name) for name in turns] for turns in cubes]
        if not hmac.compare_digest(str(given), seal(cubes)):
            raise ValueError("not the turns made on the cubes")
    except (ValueError, KeyError, TypeError) as problem:
        return {"score": 0.0, "reason": f"invalid answer: {problem}"}
    ends = [replay(SEED, depth, plan)[1] for depth, plan in zip(DEPTHS, plans)]
    solved = [info["success"] for info in ends]
    return {
        "score": sum(solved) / len(DEPTHS),
        "reason": f"solved {sum(solved)} of {len(DEPTHS)}",
        "cubes": [info["reason"] for info in ends],
        "turns": [info["turns"] for info in ends],
    }


def mixed():
    """The three cubes as the attempt starts, each with its photographs."""
    cubes = []
    for depth in DEPTHS:
        cube = Mirror()
        frame, _ = cube.reset(seed=SEED, options={"depth": depth})
        cubes.append((cube, Image.fromarray(frame)))
    return cubes


def files():
    held = {ANSWER: record([[] for _ in DEPTHS]).encode()}
    for n, (_, image) in enumerate(mixed(), 1):
        data = io.BytesIO()
        image.save(data, "PNG")
        held[f"cube{n}.png"] = data.getvalue()
    return held


def tools(server, kit):
    from mcp.types import TextContent

    cubes = []  # mixed on the first turn: ray tracing them takes longer than a tool server may take to start
    done = [[] for _ in DEPTHS]

    @server.tool(structured_output=False)
    def turn(cube: int, turns: str):
        """Turn one of the cubes, then photograph it. Turns are real and cannot be undone."""
        kit.spend()
        if cube not in range(1, len(DEPTHS) + 1):
            raise ValueError(f"Cubes are numbered 1 to {len(DEPTHS)}")
        names = turns.split()
        if not names or len(names) > LIMIT or set(names) - set(NAMES):
            raise ValueError(f"Send 1 to {LIMIT} of these turns: {' '.join(NAMES)}")
        if not cubes:
            cubes.extend(cube for cube, _ in mixed())
        world = cubes[cube - 1]
        if world.done:
            raise ValueError(f"Cube {cube} is finished: {world.info()['reason']}")
        before = world.turns
        frame, *_, info = world.play([NAMES.index(name) for name in names])
        used = names[: world.turns - before]  # it stops when solved or out of turns
        done[cube - 1] += used
        kit.vm.files.write(f"{HOME}/{ANSWER}", record(done))
        image = Image.fromarray(frame)
        where = f"{HOME}/photos/cube{cube}_{world.turns:03d}.png"
        kit.put(where, image)
        said = f"Cube {cube}: {info['reason']}, {world.turns} of {LIMIT} turns made."
        if len(used) < len(names):
            said += f" Only the first {len(used)} of these turns were made."
        said += f" Photographs saved in the VM at {where}"
        kit.note("turn", {"cube": cube, "turns": turns, "made": used}, said, image)
        return [kit.shown(image), TextContent(type="text", text=said)]
