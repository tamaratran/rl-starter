"""Full-start Dockyard work orders. Workers alone author drive commands."""

import json
from math import degrees

from PIL import Image

from truckpark.env import DockyardEnv
from truckpark.physics import REAR, point
from worlds.headless import replay

ROUTER_GOAL = "Manage workers to park the truck. A verified park earns 1, "

SCHEMA = {
    "type": "object",
    "properties": {
        "moves": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "steer": {"type": "number"},
                    "speed": {"type": "number"},
                    "seconds": {"type": "number"},
                    "repeat": {"type": "integer"},
                },
                "required": ["steer", "speed", "seconds", "repeat"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["moves"],
    "additionalProperties": False,
}
GOAL = """Plan the complete low-speed parking maneuver from rest using submit_plan.
Reverse the trailer through the bay entrance at x=38 and align its rear within 0.5 m
of (56,16), heading within 5 degrees of west. Brake and hold for a full second.
The opening spans y=13.9 to 18.1, and the back wall is at x=57. Units are metres.
East is +x, north is +y, headings are counterclockwise from east.
The cab and trailer face toward their noses. The hitch is the cab rear axle.
Wheelbase 3.65 m, trailer axle 8.75 m behind the hitch, trailer rear 11.4 m behind hitch.
Commands set steer in [-32,32] degrees (positive steers left when moving forward),
speed in [-2,2] m/s (negative reverses), duration 0.2 to 2 seconds, repeat 1 to 36.
Speed ramps at 1.8 m/s^2 and steering at 48 degrees/s. Steering persists while commanded.
Limit 36 expanded commands. Each repeated command starts from the previous speed.
You may pull forward to correct. Check braking distance and allow time to stop and hold.
The image and measured dashboard below show the initial state. Return the entire plan."""


def dashboard(env):
    p = env.pose
    return {
        "hitch_xy": [round(p.x, 2), round(p.y, 2)],
        "rear_xy": [round(v, 2) for v in point(p, p.trailer, REAR)],
        "cab_deg": round(degrees(p.cab), 1),
        "trailer_deg": round(degrees(p.trailer), 1),
        "speed": round(env.speed, 2),
    }


def scene(case, seed):
    with DockyardEnv() as env:
        frame, _ = env.reset(seed=seed, options={"case": case})
        return Image.fromarray(frame), GOAL + "\n" + json.dumps(dashboard(env))


def expand(proposal):
    if (
        not isinstance(proposal, dict)
        or set(proposal) != {"moves"}
        or not isinstance(proposal["moves"], list)
    ):
        return []
    result = []
    for move in proposal["moves"]:
        if not isinstance(move, dict) or set(move) != {
            "steer",
            "speed",
            "seconds",
            "repeat",
        }:
            return []
        values = [move.get(k) for k in ("steer", "speed", "seconds")]
        n = move.get("repeat")
        if type(n) is not int or not 1 <= n <= 36 - len(result):
            return []
        if any(
            type(x) not in (int, float) or not low <= x <= high
            for x, (low, high) in zip(values, ((-32, 32), (-2, 2), (0.2, 2)))
        ):
            return []
        result.extend([values] * n)
    return result


def execute(case, seed, proposal):
    with DockyardEnv() as env:
        env.reset(seed=seed, options={"case": case})
        actions, history = [], []
        for move in expand(proposal):
            _, _, terminal, truncated, _ = env.step(move)
            actions.append(move)
            history.append(dashboard(env))
            if terminal or truncated:
                break
    trace = {
        "environment": "dockyard",
        "options": {"case": case},
        "seed": seed,
        "actions": actions,
        "policy": "Frozen worker",
    }
    trace["verdict"] = replay(trace)
    return trace, history


def revision(prompt, proposal, trace, history):
    return (
        prompt
        + "\nYour last plan was tested in a fresh simulator. Revise the complete "
        "plan from the ORIGINAL starting position. Previous plan, test verdict, and "
        "measured dashboard after each executed command:\n"
        + json.dumps(
            [proposal, trace["verdict"]["reason"], history], separators=(",", ":")
        )
    )
