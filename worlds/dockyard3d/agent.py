"""Dockyard as an agent task: a shell in a VM, and the truck's controls in the yard.

    python -m worlds.agent run worlds.dockyard3d.agent gpt-6.3-astra --round 4

Besides `shell` and `look` (`worlds/agent`), the agent has `cab()`, which shows the view from
the driver's seat, and `drive(gear, steer_deg, gas, brake, seconds)`, which holds the controls
and shows the view afterwards. Both save the picture in the VM. The yard runs outside the VM,
so the truck's position never enters it.

The drive is live, as in the benchmark: one go, at most `LIMIT` commands, nothing taken back.
`--round` (0 to 8, default 0) picks one of the benchmark's rounds in `ROUNDS`; it reaches the
tools and `grade` as `AGENT_ROUND`.

The answer is `drive.json`: `{"commands": [...], "seal": "..."}`. `drive` writes it after every
command, so the agent cannot hand in a drive it did not make. `grade` checks the seal, drives the
commands again and uses the yard's own verdict: 1 if the truck is parked, else 0.
"""

import hashlib
import json
import os
from typing import Annotated, Literal

from PIL import Image
from pydantic import Field

from truckpark.physics import CASES
from truckpark.train import LIMIT
from worlds.agent import HOME, LIMITS

from . import Dockyard3DEnv
from .controls import validate_controls

NAME = "dockyard-agent"
ANSWER = "drive.json"
ROUNDS = [
    (case, seed) for case in CASES for seed in range(3)
]  # as in `worlds/bench/extra.py`
KEY = "dockyard-agent-7f3c1d9a52e84b06"  # never sent to the VM or returned by a tool

PROMPT = f"""You are in the driver's seat of an orange tractor pulling a white trailer, and you \
have a Linux VM to work in.

Reverse the trailer into Receiving Bay 01, the bay with green guide lines, until its rear \
corners reach the white stripe across the guides, centred, then brake and hold still for one \
second. Touch nothing. You may pull forward to correct.

Tools:
- cab(): see the current view from the driver's seat without driving.
- drive(gear, steer_deg, gas, brake, seconds): hold the controls for that long, then see the \
new view. gear is "R" (reverse) or "D" (drive), steer_deg is -32 (right) to 32 (left), gas is \
0 to 1, brake is 0 to 1, seconds is 0.2 to 2.0. Speed and steering change gradually.
- shell(command): run a command in the VM. Python (numpy, Pillow, OpenCV, scipy) is installed; \
the VM has no internet.
- look(path): see a picture file from the VM.

The picture is the windshield with the left and right side mirrors above the wide-angle \
mirrors, plus the current steering, gear, brake and gas controls overlaid at the bottom. Every \
picture is also saved in the VM, at the path the tool gives, so your code can measure it.

The drive is real: you get one, with at most {LIMIT} drive commands, and no command can be \
taken back.

Answer: your drive is written to {HOME}/{ANSWER} after every command. That file is what is \
graded, by whether the truck ends parked as described. Do not change it: a missing or changed \
file scores 0. {LIMITS} Finish by replying with one line."""


def chosen():
    """The round this attempt drives: `AGENT_ROUND`, set by the harness."""
    round = int(os.environ.get("AGENT_ROUND") or 0)
    if not 0 <= round < len(ROUNDS):
        raise ValueError(f"AGENT_ROUND is 0 to {len(ROUNDS) - 1}")
    return round


def seal(round, commands):
    text = json.dumps([KEY, round, commands], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def start(round, *, observe=True):
    case, seed = ROUNDS[round]
    env = Dockyard3DEnv()
    if not observe:
        env.render = lambda: None
    env.reset(seed=seed, options={"case": case})
    return env


def grade(text):
    try:
        answer = json.loads(text)
        commands = [validate_controls(row) for row in answer["commands"]]
        if len(commands) > LIMIT:
            raise ValueError(f"more than {LIMIT} commands")
        round = chosen()
        if seal(round, commands) != answer["seal"]:
            raise ValueError(f"{ANSWER} is not the drive that was made")
    except (ValueError, KeyError, TypeError, AttributeError) as problem:
        return {"score": 0.0, "reason": f"invalid answer: {problem}"}
    env = start(round)
    for row in commands:
        if env.done:
            break
        env.step(row)
    facts = env.info()
    reason = (
        "stopped before parking" if facts["reason"] == "driving" else facts["reason"]
    )
    case, seed = ROUNDS[round]
    return {
        "score": float(facts["success"]),
        "reason": reason,
        "case": case,
        "seed": seed,
        "commands": len(commands),
    }


def files():
    return {}


def tools(server, kit):
    from mcp.types import TextContent

    round = chosen()
    env = start(round, observe=False)
    sent = []

    def step(row):
        sent.append(row)
        env.step(row)

    # If the tool server is started again mid-attempt, carry on from the same drive.
    if kit.log.exists():
        for line in kit.log.read_text().splitlines():
            call = json.loads(line)
            if call["tool"] == "drive":
                step(call["given"])

    def shown(tool, given):
        image = Image.fromarray(Dockyard3DEnv.render(env))
        where = f"{HOME}/views/{len(sent):02d}.png"
        if env.done or len(sent) >= LIMIT:
            state = "The drive is over."
        else:
            state = f"Command {len(sent) + 1} of at most {LIMIT} is next."
        text = (
            f"{env.info()['elapsed']} s driven. {state} Your commands so far, in order: "
            f"{json.dumps(sent)}. Picture saved in the VM at {where}"
        )
        kit.note(tool, given, text, image)  # logged first: a restart replays the log
        kit.put(where, image)
        return [kit.shown(image), TextContent(type="text", text=text)]

    @server.tool(structured_output=False)
    def cab():
        """See the current view from the driver's seat, without driving."""
        kit.spend()
        return shown("cab", {})

    @server.tool(structured_output=False)
    def drive(
        gear: Literal["R", "D"],
        steer_deg: Annotated[float, Field(ge=-32, le=32)],
        gas: Annotated[float, Field(ge=0, le=1)],
        brake: Annotated[float, Field(ge=0, le=1)],
        seconds: Annotated[float, Field(ge=0.2, le=2)],
    ):
        """Hold the truck's controls for some seconds, then see the new view."""
        kit.spend()
        if env.done or len(sent) >= LIMIT:
            raise ValueError("The drive is over")
        row = validate_controls(
            {
                "gear": gear,
                "steer_deg": steer_deg,
                "gas": gas,
                "brake": brake,
                "seconds": seconds,
            }
        )
        step(row)
        result = shown("drive", row)
        answer = {"commands": sent, "seal": seal(round, sent)}
        kit.vm.files.write(f"{HOME}/{ANSWER}", json.dumps(answer))
        return result
