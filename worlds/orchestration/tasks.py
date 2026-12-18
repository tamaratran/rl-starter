"""Worker work orders for the benchmark's public task variants."""

import json

import gymnasium as gym
import numpy as np
from PIL import Image

from worlds.benchmark import variants
from worlds.cameraman.scene import CUTS, WIDTH, original
from worlds.headless import SCENARIOS, native, replay
from worlds.shop import Task
from worlds.vision_eval import CONTROLS, GOALS, action_from_call, tool_spec, visual

from . import dockyard

LIMITS = {
    "concert": 24,
    "pyraminx": 16,
    "spacewalk": 28,
    "hotel": 12,
    "grocery": 1,
    "cameraman": 6,
    "shop": 16,
    "marble": 160,
}
INSTRUCTIONS = {
    "spacewalk": "The 11 by 7 grid has one tick per command. Start at the airlock at rest. Velocity on each axis reaches [-2,2]. Thrusters and retro-brake use limited N2 propellant; brake reduces each nonzero velocity axis by 1. Avoid red truss hazards. Latch stationary at the panel and again at the airlock.",
    "hotel": "The packing record at the bottom lists the twelve items in decision order, from left to right.",
    "marble": "Tilt left, level, or right to guide the rolling marble onto the green target zone. Board tilt has inertia and the marble experiences rolling friction. Park steadily in the green zone for five ticks without rolling off either end.",
    "cameraman": "The top row shows the six original cuts in order. Below is the initial side-by-side camera view. Submit one absolute camera setting for each cut. Pan increases to the right and tilt increases downward.",
}
SHOP_GOALS = {
    Task.COMPARE: "Quote the New, in-stock kettle with the lowest total price (item price after any coupon rounded to the nearest dollar, plus shipping) and finish without changing any order.",
    Task.BUY: GOALS["shop"],
    Task.CANCEL: "Cancel the existing kettle order and finish.",
}


class WorldTask:
    def __init__(self, name, options):
        self.name = name
        self.options = options
        self.goal = SHOP_GOALS[Task(options["task"])] if name == "shop" else GOALS[name]
        if name == "cameraman":
            self.goal = "Match the original dancer framing in all six recorded cuts."
        self.ROUTER_GOAL = self.goal + " A verified win earns 1, "
        if name in CONTROLS:
            item = {"type": "string", "enum": list(CONTROLS[name])}
        else:
            fields = tool_spec(name)["input_schema"]["properties"]
            fields = {k: v for k, v in fields.items() if k not in ("mode", "memory")}
            item = {
                "type": "object",
                "properties": fields,
                "required": list(fields),
                "additionalProperties": False,
            }
        self.SCHEMA = {
            "type": "object",
            "properties": {
                "moves": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": LIMITS[name],
                    "items": item,
                }
            },
            "required": ["moves"],
            "additionalProperties": False,
        }

    def scene(self, case, seed):
        with gym.make(SCENARIOS[self.name].id) as env:
            obs, _ = env.reset(seed=seed, options=self.options)
            image = visual(self.name, obs)
            prompt = (
                f"{self.goal}\nTask settings: {json.dumps(self.options)}. "
                + INSTRUCTIONS.get(self.name, "")
            )
            if self.name == "marble":
                prompt += (
                    f" Measured x, v, target and hold ticks: {json.dumps(native(obs))}."
                )
            if self.name == "cameraman":
                # Only the task's public reference footage and initial camera observation.
                initial = Image.fromarray(obs)
                sheet = Image.new("RGB", (6 * WIDTH, 2 * initial.height))
                for i, frame in enumerate(CUTS[:-1]):
                    sheet.paste(original(frame), (i * WIDTH, 0))
                sheet.paste(initial, (0, initial.height))
                image = sheet
                prompt += f" Initial pan, tilt and zoom: {json.dumps(native(env.unwrapped.camera))}."
            return (
                image,
                prompt
                + f" Return the complete sequence in submit_plan (1–{LIMITS[self.name]} moves).",
            )

    def decode(self, proposal, space):
        if not isinstance(proposal, dict) or set(proposal) != {"moves"}:
            return []
        moves = proposal["moves"]
        if not isinstance(moves, list) or not 1 <= len(moves) <= LIMITS[self.name]:
            return []
        result = []
        for move in moves:
            if self.name in CONTROLS:
                if move not in CONTROLS[self.name]:
                    return []
                action = CONTROLS[self.name].index(move)
            elif self.name == "grocery":
                if (
                    not isinstance(move, dict)
                    or set(move) != {"eligible", "join"}
                    or type(move["join"]) is not int
                    or not isinstance(move["eligible"], list)
                ):
                    return []
                try:
                    action = action_from_call(self.name, move)
                except ValueError:
                    return []
            else:
                if (
                    not isinstance(move, dict)
                    or set(move) != {"pan", "tilt", "zoom"}
                    or any(type(v) not in (int, float) for v in move.values())
                ):
                    return []
                try:
                    action = np.array(
                        [move[k] for k in ("pan", "tilt", "zoom")], dtype=np.float64
                    )
                except OverflowError:
                    return []
            if not space.contains(action):
                return []
            result.append(action)
        return result

    def execute(self, case, seed, proposal):
        trace = {
            "environment": self.name,
            "policy": "Frozen worker",
            "seed": seed,
            "options": self.options,
            "actions": [],
        }
        history = []
        with gym.make(SCENARIOS[self.name].id) as env:
            env.reset(seed=seed, options=self.options)
            for action in self.decode(proposal, env.action_space):
                obs, reward, done, truncated, info = env.step(action)
                trace["actions"].append(native(action))
                history.append({"info": native(info), "reward": float(reward)})
                if self.name in ("shop", "marble"):
                    history[-1]["observation"] = native(obs)
                if done or truncated:
                    break
        trace["verdict"] = replay(trace)
        return trace, history

    revision = staticmethod(dockyard.revision)


def task_for(name, options):
    return dockyard if name == "dockyard" else WorldTask(name, options)


def cases():
    for name in SCENARIOS:
        for options in variants(name):
            yield name, options


def case_id(name, options):
    return options["case"] if name == "dockyard" else name
