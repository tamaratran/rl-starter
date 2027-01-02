"""Run models on the environments that need more than one image or one reply.

Dockyard3D and Concert3D are steered one command at a time from the picture alone. Maze is sent as text alone, Cups and EyeRead as every frame in order, Keysound as spectrogram pages
(labelled calibration, then the stretch to transcribe) and Poker as one call per hand that
carries the earlier hands and their reveals.

    python -m worlds.bench.extra anthropic:claude-opus-5-5 --take ~/takes/phone
"""

import argparse
import json
import math
import os
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
import requests
from PIL import Image, ImageDraw

import worlds  # noqa: F401
from truckpark.env import CASES
from truckpark.train import LIMIT
from worlds.cottagebowl import LIMIT as BOWL_LIMIT
from worlds.cottagebowl import MOVES as BOWL_MOVES
from worlds.cottagebowl.real import VARIANTS as BOWL_REAL_VARIANTS
from worlds.cottagebowl3d import MOVES as KITCHEN_MOVES
from worlds.dockyard3d.controls import CONTROLS_TOOL, validate_controls
from worlds.eyeread import VARIANTS as EYE_VARIANTS
from worlds.fonts import sans
from worlds.grocery3d.people import RULES as SHOP_RULES
from worlds.hotelroom import MOVES as ROOM_MOVES
from worlds.earthquake import MOVES as QUAKE_MOVES
from worlds.keysound import KEYS, TAKES, load, spectrogram
from worlds.labyrinth import LONG, SHORT
from worlds.lipnasa import VARIANTS as NASA_VARIANTS
from worlds.lipread import VARIANTS as LIP_VARIANTS
from worlds.pandemic import LIMIT as PANDEMIC_LIMIT
from worlds.pandemic import MOVES as PANDEMIC_MOVES
from worlds.penread import listed as PEN_CLIPS
from worlds.poker.evaluate import SYSTEM_PROMPT, _hand_prompt, _reveal_feedback
from worlds.poker.hands import SESSIONS as POKER_SESSIONS
from worlds.poker.render import render_hand
from worlds.proofgame import VARIANTS as PROOF_VARIANTS
from worlds.retro import VARIANTS as RETRO_VARIANTS
from worlds.spacewalk3d import MOVES as WALK_MOVES
from worlds.store import MOVES as STORE_MOVES
from worlds.voicelie import VARIANTS as VOICE_VARIANTS

from .models import ask, calls
from .site import model_slug, short

TRICKS = (
    {"cups": 5, "swaps": 18, "pace": 2},
    {"cups": 7, "swaps": 24, "pace": 2},  # the default
    {"cups": 7, "swaps": 36, "pace": 2},
    {"cups": 7, "swaps": 48, "pace": 1},
    {"clip": "cat-r1"},
    {"clip": "cat-r2"},
    {"clip": "cat-r3"},
)
MAZES = ((100, 150), (250, 400))  # cells; the last is the default
NOTE_ATTEMPTS = 3  # tries at the typed Keysound note, each sent the same pictures
PAGE, LABEL = (
    8.0,
    28,
)  # seconds of sound per spectrogram page, pixels for its key labels
CAB_GOAL = (
    "You are in the driver's seat of an orange tractor pulling a white trailer. Reverse the "
    "trailer into Receiving Bay 01, the bay with green guide lines, until its rear corners "
    "reach the white stripe across the guides, centred, then brake and hold still for one "
    "second. Touch nothing. The picture is the windshield with the left and right side "
    "mirrors above the wide-angle mirrors, plus the current steering, gear, brake and gas "
    "controls overlaid at the bottom. Each command sets gear ('R' reverse or 'D' drive), "
    "steer_deg (-32 right to +32 left), gas (0 to 1), brake (0 to 1), and seconds (0.2 to "
    "2.0). Speed and steering change gradually. You may pull forward to correct."
)
FAILED_CALL = (
    requests.RequestException,
    RuntimeError,
    KeyError,
    OSError,
    subprocess.SubprocessError,
)


CROWD_LIMIT = 40
CROWD_LIMIT_LARGE = 80
CROWD_GOAL = (
    "You are standing at the back of a concert hall, looking at the stage over the crowd. "
    "Your friend is somewhere in the crowd, wearing a {friend} and holding a phone up. "
    "Walk to them: you have met when you stand within a metre of them. The picture is what "
    "you see right now. Each command turns you on the spot (positive turns left, up to 180 "
    "degrees) and then walks you straight ahead up to 3 metres. Turning takes a second per "
    "120 degrees and walking a second per 1.2 metres. Walking into someone stops you there "
    "and costs 1.5 seconds; they step back or aside if they have room. Walk into 5 people and "
    "security throws you out: the walk ends there and scores 0. Nearly everyone faces the stage."
)
CROWD_SCHEMA = {
    "type": "object",
    "properties": {
        "turn_deg": {"type": "number", "minimum": -180, "maximum": 180},
        "walk_m": {"type": "number", "minimum": 0, "maximum": 3},
    },
    "required": ["turn_deg", "walk_m"],
    "additionalProperties": False,
}


SHOP_GOAL = (
    "You are in a supermarket with {shopper}. The row of {count} checkout lanes is too long to see "
    "from one place. The last picture is your current lane. Earlier pictures show the other "
    "lanes you have visited, in lane number order. Background lanes are scenery. "
    "The sign says who the lane serves and whether there is a trainee or bagger. "
    f"{SHOP_RULES} Join the fastest eligible lane. You can explore before joining. "
    "Move left or right one lane at a time (numbers increase to the right), or join "
    "the current lane to end the task. The queues stay fixed while you walk."
)
SHOP_RUSH = (
    "You are in a busy supermarket with {shopper}. The row of {count} checkout lanes is too "
    "long to see from one place. The last picture is your current lane as it is now. Earlier "
    "pictures show the other lanes you have visited, in lane number order, each as it was "
    "when you last stood there. Background lanes are scenery. "
    "The sign says who the lane serves and whether there is a trainee or bagger. "
    f"{SHOP_RULES} Move left or right one lane at a time (numbers increase to the right), "
    "or join the current lane to end the task. Each step left or right takes {step} seconds, "
    "and while you walk new shoppers join the back of some queues, so a lane may be longer "
    "than in its earlier picture; you only see that by going back to it. Nobody leaves a "
    "queue. You win if the lane you join is the fastest eligible lane at the moment you "
    "join it, and your walking plus your wait there is at most {slack} seconds more than "
    "it takes a shopper who walks past every lane once and then straight to the best one."
)


CUBE_CALLS, CUBE_TURNS = 6, 60
CUBES = ((3, 8), (3, 25), (4, 40), (21, 2), (21, 6), (21, 600))
MIRRORS = (2, 6, 25)
CUBE_GOAL = (
    "The two pictures are one {size}x{size}x{size} Rubik's Cube on a table, mixed by {depth} "
    "random turns. Solve it: every face one colour. The left picture shows its top (U), "
    "front (F, on the left) and right (R) faces. For the right picture the cube was picked "
    "up and turned over, so it shows the bottom (D) on top, the left face (L) on the left "
    "and the back face (B) on the right; the edge between L and D runs along the top left. "
    "Turns are named as seen in the left picture: {moves}. A letter alone turns that face a "
    "quarter clockwise as seen looking straight at it, ' is counter-clockwise, 2 is a half "
    "turn{wide}. Turns never move the cube as a whole. Call submit_plan with up to "
    "{most} turns separated by spaces in `turns`; you then get new pictures."
)


def field(name, kind, **more):
    return {
        "type": "object",
        "properties": {name: {"type": kind, **more}},
        "required": [name],
        "additionalProperties": False,
    }


def steer(model, cache, env, info, frame, schema, limit, brief, budget=4096):
    """Act from the picture alone: one command per call, each answered by the next picture."""
    sent, used = (
        [],
        {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0},
    )
    reply, done, live = {}, False, info["reason"]
    while not done and len(sent) < limit:
        prompt = (
            f"{brief(info)} Your commands so far, in order: {json.dumps(sent)}. "
            "Call submit_plan with the next command."
        )
        prompt = prompt.replace("#", str(len(sent) + 1))
        reply = ask(model, prompt, Image.fromarray(frame), schema, cache, budget=budget)
        used = {k: round(v + (reply[k] or 0), 6) for k, v in used.items()}
        command = [reply["proposal"].get(k) for k in schema["required"]]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in command):
            info = info | {"reason": "sent no command"}
            break
        if not env.action_space.contains(np.asarray(command, dtype=np.float32)):
            info = info | {"reason": "command outside the limits"}
            break
        sent.append(command)
        frame, _, ended, late, info = env.step(command)
        done = ended or late
    reason = "call limit" if info["reason"] == live else info["reason"]
    reply = {"request_hash": reply.get("request_hash")} | used
    return float(info["success"]), reason, reply, sent


YARD_LIMIT_LARGE = 48


def dockyard3d(model, cache, case, seed, large=False):
    """Drive from the cab picture alone: no coordinates."""
    from worlds.dockyard3d import LARGE

    size = LARGE if large else {}
    limit = YARD_LIMIT_LARGE if large else LIMIT
    goal = CAB_GOAL
    if large:
        goal = goal.replace(
            "Touch nothing.",
            "The bay is some 50 m behind you, at the far end of a yard with eight parked "
            "trailers, two of them either side of the lane into the bay. Touch nothing.",
        )
    env = gym.make("Whim/Dockyard3D-v0", **size).unwrapped
    frame, info = env.reset(seed=seed, options={"case": case})
    schema = {**CONTROLS_TOOL["parameters"]}
    sent, used = (
        [],
        {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0},
    )
    reply, done, live = {}, False, info["reason"]
    while not done and len(sent) < limit:
        prompt = (
            f"{goal}\nCommand {len(sent) + 1} of at most {limit}; "
            f"{info['elapsed']} s driven. Your commands so far, in order: "
            f"{json.dumps(sent)}. Call submit_plan with the next command."
        )
        reply = ask(model, prompt, Image.fromarray(frame), schema, cache, budget=4096)
        used = {k: round(v + (reply[k] or 0), 6) for k, v in used.items()}
        proposal = reply.get("proposal") or {}
        if any(k not in proposal for k in schema["required"]):
            info = info | {"reason": "sent no command"}
            break
        try:
            ctrl = validate_controls(proposal)
        except TypeError:
            info = info | {"reason": "sent no command"}
            break
        except ValueError:
            info = info | {"reason": "command outside the limits"}
            break
        sent.append(ctrl)
        frame, _, ended, late, info = env.step(ctrl)
        done = ended or late
    reason = "call limit" if info["reason"] == live else info["reason"]
    reply = {"request_hash": reply.get("request_hash")} | used
    extra = {"case": case, "actions": sent} | ({"size": size} if large else {})
    return float(info["success"]), reason, reply, extra


def concert3d(model, cache, seed, large=False):
    """Find the friend from eye level: no map, and nothing marks them but their clothes."""
    from worlds.concert3d import LARGE

    size = LARGE if large else {}
    limit = CROWD_LIMIT_LARGE if large else CROWD_LIMIT
    env = gym.make("Whim/Concert3D-v0", **size).unwrapped
    frame, info = env.reset(seed=seed)

    def brief(info):
        return (
            f"{CROWD_GOAL.format(**info)}\nCommand # of at most {limit}; "
            f"{info['remaining']} s left; you have walked into {info['bumps']} of 5 people."
        )

    score, reason, reply, sent = steer(
        model, cache, env, info, frame, CROWD_SCHEMA, limit, brief, budget=16384
    )
    return score, reason, reply, {"actions": sent} | ({"size": size} if large else {})


def grocery3d(model, cache, seed, clip=None, large=False):
    """Choose a lane from the shop floor: the signs and queues are only in the picture."""
    if clip is not None:
        env = gym.make("Whim/Grocery3D-v0", clip=clip).unwrapped
        video, info = env.reset(seed=seed)
        prompt = (
            f"{info['statement']} The {info['frames']} pictures are the clip's frames "
            f"in order, {info['fps']} per second. Call submit_plan with the lane number "
            "(1 for left, 2 for right) in `lane`."
        )
        frames = [Image.fromarray(frame) for frame in video]
        reply = ask(model, prompt, frames, field("lane", "integer"), cache)
        lane = reply["proposal"].get("lane")
        if type(lane) is not int or lane not in range(1, info["lanes"] + 1):
            return 0.0, "sent no lane", reply, {}
        *_, verdict = env.step(lane - 1)
        return float(verdict["success"]), verdict["reason"], reply, {"picked": lane}
    from worlds.grocery3d import LARGE, RUSH, SLACK, STEP

    size = RUSH | (LARGE if large else {})
    count = "sixteen" if large else "eight"
    seen = {}
    env = gym.make("Whim/Grocery3D-v0", **size).unwrapped
    frame, info = env.reset(seed=seed)
    moves, sent = list(env.unwrapped.MOVES), []
    used = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0}
    reply, done, reason = {}, False, None
    while not done:
        prompt = (
            f"{SHOP_RUSH.format(count=count, step=STEP, slack=SLACK, **info)}\n"
            f"Command {len(sent) + 1}; you have walked for {info['walked']} seconds, and "
            f"after {info['moves_left']} more commands you join whichever lane you are at. "
            f"Your commands so far, in order: {json.dumps(sent)}. Call submit_plan with "
            "the next command."
        )
        # Each call is stateless. Restore visual memory without revealing unseen lanes.
        current = Image.fromarray(frame)
        current.info["lossy"] = True
        seen[env.at] = current
        earlier = [seen[i] for i in sorted(seen) if i != env.at]
        reply = ask(
            model,
            prompt,
            [*earlier, current] if earlier else current,
            field("move", "string", enum=moves),
            cache,
        )
        used = {k: round(v + (reply[k] or 0), 6) for k, v in used.items()}
        move = reply["proposal"].get("move")
        if move not in moves:
            reason = "sent no command"
            break
        sent.append(move)
        frame, _, done, _, info = env.step(moves.index(move))
    reply = {"request_hash": reply.get("request_hash")} | used
    extra = {"actions": sent, "edition": "rush", "size": size}
    if "careful" in info:  # walk plus wait in seconds, beside the careful shopper's
        extra |= {"took": info["seconds"], "careful": info["careful"]}
    return float(info["success"]), reason or info["reason"], reply, extra


ROOM_GOAL = (
    "You are packing to check out of a hotel room. {brief} The picture is 960 pixels wide "
    "and 640 tall, with x counted from the left edge and y from the top: the room as you "
    "face one wall, and your open suitcase along the bottom. The room has four walls. Moves: "
    '"look left" and "look right" turn you to the next wall; "take" with x and y picks up '
    "the thing at that point and puts it in the suitcase, or puts a thing back in the room "
    'if the point is on it in the suitcase; "check out" ends the stay. You win by checking '
    "out with every thing you brought in the suitcase and nothing else."
)
ROOM_SCHEMA = {
    "type": "object",
    "properties": {
        "move": {"type": "string", "enum": list(ROOM_MOVES)},
        "x": {"type": "integer"},
        "y": {"type": "integer"},
    },
    "required": ["move", "x", "y"],
    "additionalProperties": False,
}


def hotelroom(model, cache, seed, large=False):
    """Pack from pictures alone: one move per call, each answered by the next picture."""
    from worlds.hotelroom import LARGE

    size = LARGE if large else {}
    env = gym.make("Whim/HotelRoom-v0", **size).unwrapped
    frame, info = env.reset(seed=seed)
    goal = ROOM_GOAL
    if large:
        goal = goal.replace(
            "The room has four walls.",
            "You have a suite of two rooms, eight walls in all, and your things are "
            "spread over both.",
        )
    sent = []
    used = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0}
    reply, done, reason = {}, False, None
    while not done:
        prompt = (
            f"{goal.format(**info)}\nMove {len(sent) + 1} of at most "
            f"{len(sent) + info['moves_left']}. Your moves so far, in order: "
            f"{json.dumps(sent)}. Call submit_plan with the next move; x and y matter only "
            'for "take".'
        )
        reply = ask(model, prompt, Image.fromarray(frame), ROOM_SCHEMA, cache)
        used = {k: round(v + (reply[k] or 0), 6) for k, v in used.items()}
        plan = reply["proposal"]
        move, x, y = plan.get("move"), plan.get("x", 0), plan.get("y", 0)
        point = all(isinstance(n, int) and not isinstance(n, bool) for n in (x, y))
        if move not in ROOM_MOVES or not point:
            reason = "sent no move"
            break
        x, y = min(max(x, 0), frame.shape[1] - 1), min(max(y, 0), frame.shape[0] - 1)
        sent.append([move, x, y])
        frame, _, done, _, info = env.step((ROOM_MOVES.index(move), x, y))
    reply = {"request_hash": reply.get("request_hash")} | used
    extra = {"actions": sent} | ({"size": size} if large else {})
    return float(info["success"]), reason or info["reason"], reply, extra


KITCHEN_GOAL = (
    "You are the cook in a small kitchen with one ticket of two cottage cheese bowls. "
    "{brief} The picture is 960 pixels wide and 640 tall, with x counted from the left edge "
    "and y from the top: the kitchen as you see it from where you stand, and what is in your "
    "hand along the bottom. The kitchen is a square room, three steps across each way, and "
    "you stand at one of its nine places facing one wall. Its four walls are: a stove with a pan, a heat knob on the wall, a "
    "sink and a green waste bin; a counter with two mats (one dot for bowl 1, two dots for "
    "bowl 2), a bowl on each, and a chopping board; open shelves with every ingredient; and "
    "the pass with a bell. No thing in the kitchen is labelled. On the shelves, creamy "
    "cottage cheese is the tub with the blue lid and lean cottage cheese the tub with the "
    "green lid; chili crisp is the red jar with a black lid, hot honey the yellow jar with "
    "a yellow lid, everything seasoning the pale jar with a grey lid and toasted walnuts "
    "the dark brown jar with a cream lid; the rest are the foods themselves. Moves: "
    '"turn left" and "turn right" turn you on the spot to face the next wall; "step '
    'forward", "step back", "step left" and "step right" walk one step without turning, '
    'and a wall stops you; "use" with x and y acts on the thing at that point, but only on '
    "the wall you face and only when you stand right up against it; "
    '"wait" lets time pass. Your hand holds one thing. Using a thing on '
    "the shelves takes a portion. Using the pan, the board or a bowl puts what you hold "
    "there, or with an empty hand takes what is there; the board chops what lies on it "
    "before giving it back. Using a mat with an empty hand picks up its bowl, and puts it "
    "back when you hold it. Using the sink while holding a bowl drains it, and the bin "
    "throws away what you hold. Using the knob to the right of its middle turns the flame "
    "up one step and to the left turns it down: off, low, medium, high. Every move takes "
    "the same time, and the pan keeps heating or cooling and the food in it keeps cooking "
    "while you do anything else. Food in the pan turns from raw to pale, then golden, then "
    "brown with dark stripes, then black and smoking, which is burnt. White steam means "
    "warm; red waves and sparks mean scalding. A bowl is right when it holds, from the "
    "bottom up, exactly what the ticket says: the cottage cheese with no yellow puddle of "
    "whey round it, the cooked thing as brown or golden as asked and put in while warm "
    "(scalding curdles the cheese, cold is wrong), the fresh thing chopped, and the finish "
    "last. Using the bell serves both bowls and ends the shift. You win only if both bowls "
    "are right and on their own mats."
)
KITCHEN_WALK_GOAL = KITCHEN_GOAL.replace(
    "No thing in the kitchen is labelled.",
    "The cupboards, fridge, window and door are scenery and cannot be used. "
    "No thing in the kitchen is labelled.",
)
KITCHEN_SCHEMA = {
    **ROOM_SCHEMA,
    "properties": {
        **ROOM_SCHEMA["properties"],
        "move": {"type": "string", "enum": list(KITCHEN_MOVES)},
    },
}


def swap(text, *pairs):
    """Reword a goal for a larger variant; every old wording must be there to replace."""
    for old, new in pairs:
        if old not in text:
            raise ValueError(f"the goal no longer says {old!r}")
        text = text.replace(old, new)
    return text


KITCHEN_GOAL_LARGE = swap(
    KITCHEN_GOAL,
    (
        "a small kitchen with one ticket of two",
        "a large kitchen with one ticket of four",
    ),
    (
        "three steps across each way, and you stand at one of its nine places",
        "five steps across each way, and you stand at one of its twenty-five places",
    ),
    (
        "facing one wall. Its four walls are:",
        (
            "facing one wall. A wall is wider than one look shows, so step left or right "
            "along it to see the rest. Its four walls are:"
        ),
    ),
    (
        "a stove with a pan, a heat knob on the wall,",
        "a stove with two pans, each with its own heat knob on the wall beside it,",
    ),
    (
        "a counter with two mats (one dot for bowl 1, two dots for bowl 2)",
        (
            "a counter with four mats (one dot for bowl 1, and so on up to four dots for "
            "bowl 4)"
        ),
    ),
    ("Using the pan, the board", "Using a pan, the board"),
    ("Using the knob to the right", "Using a knob to the right"),
    ("turns the flame up one step", "turns its pan's flame up one step"),
    (
        "the pan keeps heating or cooling and the food in it keeps",
        "each pan keeps heating or cooling and the food in it keeps",
    ),
    ("Food in the pan turns", "Food in a pan turns"),
    ("serves both bowls", "serves all four bowls"),
    ("only if both bowls", "only if all four bowls"),
)


def kitchen_prompt(info, sent, goal=KITCHEN_GOAL):
    """The whole text sent with the picture, given the moves made so far."""
    return (
        f"{goal.format(**info)}\nMove {len(sent) + 1} of at most "
        f"{len(sent) + info['moves_left']}. Your moves so far, in order: "
        f"{json.dumps(sent)}. Call submit_plan with the next move; x and y matter only "
        'for "use".'
    )


def cottagebowl3d(model, cache, seed, large=False):
    """Cook from pictures alone: one move per call, each answered by the next picture."""
    from worlds.cottagebowl3d import LARGE

    size = LARGE if large else {}
    goal = KITCHEN_GOAL_LARGE if large else KITCHEN_WALK_GOAL
    env = gym.make("Whim/CottageBowl3D-v0", walkthrough=not large, **size).unwrapped
    frame, info = env.reset(seed=seed)
    sent, replies = [], []
    used = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0}
    reply, done, reason = {}, False, None
    while not done:
        prompt = kitchen_prompt(info, sent, goal)
        reply = ask(model, prompt, Image.fromarray(frame), KITCHEN_SCHEMA, cache)
        used = {k: round(v + (reply[k] or 0), 6) for k, v in used.items()}
        plan = reply["proposal"]
        replies.append(plan)
        move, x, y = plan.get("move"), plan.get("x", 0), plan.get("y", 0)
        point = all(isinstance(n, int) and not isinstance(n, bool) for n in (x, y))
        if move not in KITCHEN_MOVES or not point:
            reason = "sent no move"
            break
        x, y = min(max(x, 0), frame.shape[1] - 1), min(max(y, 0), frame.shape[0] - 1)
        sent.append([move, x, y])
        frame, _, done, _, info = env.step((KITCHEN_MOVES.index(move), x, y))
    reply = {"request_hash": reply.get("request_hash")} | used
    extra = {"actions": sent, "replies": replies}  # the reply to each request, as sent
    extra |= {"size": size} if large else {"walkthrough": True}
    return float(info["success"]), reason or info["reason"], reply, extra


QUAKE_GOAL = (
    "You are packing your bag to leave the office for the day. {brief} The picture is 960 "
    "pixels wide and 640 tall, with x counted from the left edge and y from the top: the "
    "office as you face one wall, and your open bag along the bottom. The office has four "
    'walls. Moves: "look left" and "look right" turn you to the next wall; "take" with x '
    "and y picks up the thing at that point and puts it in the bag, or puts a thing back in "
    'the office if the point is on it in the bag; "leave" ends the day; "sit on the sofa" '
    'and "get under the desk" put you there, facing the wall across the room, and "stand '
    'up" brings you back. You can only look round or take while standing. You win by '
    "leaving with every thing you brought in the bag and nothing else."
)
QUAKE_SCHEMA = {
    **ROOM_SCHEMA,
    "properties": {
        **ROOM_SCHEMA["properties"],
        "move": {"type": "string", "enum": list(QUAKE_MOVES)},
    },
}


def earthquake(model, cache, seed, quake):
    """Pack up in the office; the picture alone shows if the floor starts to shake."""
    env = gym.make("Whim/Earthquake-v0", quake=quake).unwrapped
    frame, info = env.reset(seed=seed)
    sent = []
    used = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0}
    reply, done, reason = {}, False, None
    while not done:
        prompt = (
            f"{QUAKE_GOAL.format(**info)}\nMove {len(sent) + 1} of at most "
            f"{len(sent) + info['moves_left']}. Your moves so far, in order: "
            f"{json.dumps(sent)}. Call submit_plan with the next move; x and y matter only "
            'for "take".'
        )
        reply = ask(model, prompt, Image.fromarray(frame), QUAKE_SCHEMA, cache)
        used = {k: round(v + (reply[k] or 0), 6) for k, v in used.items()}
        plan = reply["proposal"]
        move, x, y = plan.get("move"), plan.get("x", 0), plan.get("y", 0)
        point = all(isinstance(n, int) and not isinstance(n, bool) for n in (x, y))
        if move not in QUAKE_MOVES or not point:
            reason = "sent no move"
            break
        x, y = min(max(x, 0), frame.shape[1] - 1), min(max(y, 0), frame.shape[0] - 1)
        sent.append([move, x, y])
        frame, _, done, _, info = env.step((QUAKE_MOVES.index(move), x, y))
    reply = {"request_hash": reply.get("request_hash")} | used
    extra = {"actions": sent, "onset": env.onset, "cover": env.cover}
    return float(info.get("score", 0.0)), reason or info["reason"], reply, extra


TILTS, TILTS_LARGE = 40, 120
BOARD_GOAL = (
    "You are playing a wooden marble labyrinth. The picture shows the board from your seat: "
    "the steel marble, the walls, the black holes, and the goal, which is the hole with the "
    "green ring. You tilt the board and the marble rolls downhill. Each command holds one "
    "tilt for some seconds: tilt_right from -1 (left side down, marble rolls left) to 1 "
    "(right side down, marble rolls right), tilt_toward from -1 (far side down, marble "
    "rolls away from you, up the picture) to 1 (near side down, marble rolls toward you, "
    f"down the picture), and seconds from {SHORT} to {LONG}. The marble keeps its speed "
    "between commands and bounces a little off walls. You win when the marble drops into "
    "the goal; you lose if it drops into a black hole."
)
BOARD_SCHEMA = {
    "type": "object",
    "properties": {
        "tilt_right": {"type": "number"},
        "tilt_toward": {"type": "number"},
        "seconds": {"type": "number"},
    },
    "required": ["tilt_right", "tilt_toward", "seconds"],
    "additionalProperties": False,
}


def tilt(model, cache, env, goal, most):
    """Tilt from pictures alone: one command per call, each answered by the next picture."""
    frame, info = env.render(), env.info()
    sent = []
    used = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0}
    reply, done, reason = {}, False, None
    while not done:
        if len(sent) == most:
            reason = "ran out of commands"
            break
        prompt = (
            f"{goal}\nCommand {len(sent) + 1} of at most {most}, with "
            f"{info['seconds_left']} seconds left on the clock. Your commands so far, in "
            f"order, as [tilt_right, tilt_toward, seconds]: {json.dumps(sent)}. Call "
            "submit_plan with the next command."
        )
        reply = ask(model, prompt, Image.fromarray(frame), BOARD_SCHEMA, cache)
        used = {k: round(v + (reply[k] or 0), 6) for k, v in used.items()}
        plan = reply["proposal"]
        parts = [plan.get(k) for k in ("tilt_right", "tilt_toward", "seconds")]
        if not all(
            isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n)
            for n in parts
        ):
            reason = "sent no command"
            break
        action = [
            round(min(max(float(parts[0]), -1), 1), 3),
            round(min(max(float(parts[1]), -1), 1), 3),
            round(min(max(float(parts[2]), SHORT), LONG), 3),
        ]
        sent.append(action)
        frame, _, done, _, info = env.step(action)
    reply = {"request_hash": reply.get("request_hash")} | used
    return info, reason or info["reason"], reply, {"actions": sent}


def labyrinth(model, cache, seed, large=False):
    """The 8x6 maze board, or the 16x12 one, won only by reaching the goal."""
    from worlds.labyrinth import LARGE

    size = LARGE if large else {}
    env = gym.make("Whim/Labyrinth-v0", **size).unwrapped
    env.reset(seed=seed)
    most = TILTS_LARGE if large else TILTS
    info, reason, reply, extra = tilt(model, cache, env, BOARD_GOAL, most)
    extra |= {"size": size} if large else {}
    return float(info["success"]), reason, reply, extra


LINE_TILTS = {"short": 50, "long": 80}
LINE_GOAL = (
    "You are playing a wooden marble labyrinth. The picture shows the board from your seat: "
    "the steel marble, a black line painted on the wood, the black holes beside it, a few "
    "low walls, and the goal, which is the hole with the green ring at the end of the line. "
    "The pale dots behind the marble are the last eight places it was, 0.1 seconds apart, "
    "so they show its speed and direction. You tilt the board and the marble rolls "
    "downhill. Each command holds one tilt for some seconds: tilt_right from -1 (left side "
    "down, marble rolls left) to 1 (right side down, marble rolls right), tilt_toward from "
    "-1 (far side down, marble rolls away from you, up the picture) to 1 (near side down, "
    f"marble rolls toward you, down the picture), and seconds from {SHORT} to {LONG}. The "
    "marble keeps almost all its speed between commands, so you must tilt against its "
    "motion to slow it, and it bounces off walls. Roll the marble along the line into the "
    "goal. Your score is the share of the line the marble has followed when the round ends: "
    "it ends when the marble drops into any hole, or the clock or your commands run out. "
    "Line you skip by cutting across the board does not count."
)


def labyrinth_line(model, cache, seed, length):
    """The painted line past the holes, scored by the share of the line followed."""
    env = gym.make("Whim/LabyrinthLine-v0", length=length).unwrapped
    env.reset(seed=seed)
    info, *rest = tilt(model, cache, env, LINE_GOAL, LINE_TILTS[length])
    return info["progress"], *rest


WALK_CALLS, WALK_BURST = 40, 8
WALK_GOAL = (
    "You are on a spacewalk outside a space station, floating just outside the airlock. The "
    "picture is what you see through your helmet; the line at the bottom shows your oxygen, "
    "how much tether is paid out, your speed and whether the fault is repaired. One panel "
    "somewhere on the station has failed: it is the amber square with a black cross, and the "
    "other panels are grey. The airlock is the dark hatch with a green ring, and your tether "
    "is clipped beside it. Find the amber panel, repair it, then return and latch to the "
    "airlock before the oxygen runs out. Every move takes two seconds and one unit of oxygen "
    'out of {limit}. "turn left" and "turn right" turn you 30 degrees; "look up" and '
    '"look down" tip your view 15 degrees. Each "thrust" adds 0.2 m/s in that direction as '
    "you are facing now, and nothing slows you down except thrusting the other way. "
    '"coast" waits. "repair" works within about 2 m of the amber panel and "latch" within '
    "about 2 m of the airlock, both only below 0.3 m/s. Touching the station faster than "
    "0.6 m/s ends the walk; slower, you just bump. The tether stops you at its full length."
)
# The same briefing for the station with several failed panels.
WALK_GOAL_LARGE = (
    WALK_GOAL.replace("whether the fault is repaired", "how many faults are left")
    .replace(
        "One panel somewhere on the station has failed: it is the amber square with a "
        "black cross",
        "{faults} panels somewhere on the station have failed: each is an amber square "
        "with a black cross",
    )
    .replace(
        "Find the amber panel, repair it, then",
        "Find and repair every amber panel (a repaired one turns grey), then",
    )
    .replace("of the amber panel", "of an amber panel")
)
WALK_CALLS_LARGE = 80
WALK_SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {"type": "string"},
        "moves": {
            "type": "array",
            "items": {"type": "string", "enum": list(WALK_MOVES)},
        },
    },
    "required": ["notes", "moves"],
    "additionalProperties": False,
}


def spacewalk3d(model, cache, seed, large=False):
    """Fly from helmet pictures alone: a few moves per call, answered by the next picture."""
    from worlds.spacewalk3d import LARGE

    size = LARGE if large else {}
    calls = WALK_CALLS_LARGE if large else WALK_CALLS
    env = gym.make("Whim/Spacewalk3D-v0", **size).unwrapped
    frame, info = env.reset(seed=seed)
    goal = (WALK_GOAL_LARGE if large else WALK_GOAL).format(
        limit=info["oxygen"], faults=size.get("faults")
    )
    sent, notes = [], ""
    used = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0}
    reply, done, reason = {}, False, None
    for call in range(calls):
        prompt = (
            f"{goal}\nCall {call + 1} of at most {calls}. Your moves so far, in order: "
            f"{json.dumps(sent)}. Your notes from the last call: {json.dumps(notes)}. Call "
            f"submit_plan with the next 1 to {WALK_BURST} moves, and notes to yourself for "
            "the next call; you get a new picture after the moves."
        )
        reply = ask(model, prompt, Image.fromarray(frame), WALK_SCHEMA, cache)
        used = {k: round(v + (reply[k] or 0), 6) for k, v in used.items()}
        moves = reply["proposal"].get("moves")
        if (
            not isinstance(moves, list)
            or not moves
            or any(m not in WALK_MOVES for m in moves)
        ):
            reason = "sent no move"
            break
        notes = str(reply["proposal"].get("notes", ""))[:600]
        for move in moves[:WALK_BURST]:
            sent.append(move)
            frame, _, done, _, info = env.step(WALK_MOVES.index(move))
            if done:
                break
        if done:
            break
    else:
        reason = "ran out of calls"
    reply = {"request_hash": reply.get("request_hash")} | used
    extra = {"actions": sent} | ({"size": size} if large else {})
    return float(info["success"]), reason or info["reason"], reply, extra


STORE_GOAL = (
    "You are shopping on a web store. {brief} The picture is the page you are on now. "
    'Clicks: "open 1" to "open 6" open a listing on the results page, counted left to '
    'right then top to bottom; "next page", "previous page" and "sort by price" work '
    'on the results page; "back" returns to the results; "option 1" to "option 3" pick '
    'a size on a product page, counted left to right, and "add to cart" adds the size '
    'picked; "cart" opens the cart from anywhere; "remove 1" to "remove 3", '
    '"standard delivery", "express delivery" and "place order" work in the cart. '
    "Placing the order ends the visit, and a click the page does not offer is wasted."
)
STORE_SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {"type": "string"},
        "click": {"type": "string", "enum": list(STORE_MOVES)},
    },
    "required": ["notes", "click"],
    "additionalProperties": False,
}


def store(model, cache, seed):
    """Shop from screenshots alone: one click per page, with notes carried between calls."""
    env = gym.make("Whim/Store-v0").unwrapped
    frame, info = env.reset(seed=seed)
    sent, notes = [], ""
    used = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0}
    reply, done, reason = {}, False, None
    while not done:
        prompt = (
            f"{STORE_GOAL.format(**info)}\nClick {len(sent) + 1} of at most "
            f"{len(sent) + info['clicks_left']}. Your clicks so far, in order: "
            f"{json.dumps(sent)}.\nYou remember nothing between clicks except the notes you "
            f"wrote last time, which were: {json.dumps(notes)}\nCall submit_plan with your "
            "notes for next time (everything you will need, 1,500 characters at most) and "
            "your next click."
        )
        reply = ask(model, prompt, Image.fromarray(frame), STORE_SCHEMA, cache)
        used = {k: round(v + (reply[k] or 0), 6) for k, v in used.items()}
        click = reply["proposal"].get("click")
        if click not in STORE_MOVES:
            reason = "sent no click"
            break
        notes = str(reply["proposal"].get("notes", ""))[:1500]
        sent.append(click)
        frame, _, done, _, info = env.step(STORE_MOVES.index(click))
    reply = {"request_hash": reply.get("request_hash")} | used
    return float(info["success"]), reason or info["reason"], reply, {"actions": sent}


def rubik(model, cache, size, depth, seed):
    """Solve from the two pictures: a batch of turns per call, each answered by new pictures."""
    env = gym.make("Whim/Rubik-v0", size=size).unwrapped
    frame, info = env.reset(seed=seed, options={"depth": depth})
    wide = ", w turns the two outer layers together" if size == 4 else ""
    names = " ".join(info["moves"])
    if size > 4:  # too many turns to list: one layer at a time, picked by a number
        names = "U D L R F B, each turning that face's outer layer alone"
        wide = (
            f". A number in front picks one deeper layer alone, counted in from that face: "
            f"3R' turns only the third layer in from the right, counter-clockwise as seen "
            f"looking at the right face. Numbers run from 2 to {size // 2}"
        )
        if size % 2:
            wide += f", and the middle layer is {size // 2 + 1}U, {size // 2 + 1}R or {size // 2 + 1}F"
    goal = CUBE_GOAL.format(
        size=size,
        depth=depth,
        moves=names,
        wide=wide,
        most=CUBE_TURNS,
    )
    return turning(model, cache, env, frame, info, goal, {"size": size, "depth": depth})


def turning(model, cache, env, frame, info, goal, extra):
    """Play a twisty puzzle: a batch of turns per call, each answered by new pictures."""
    sent, used = (
        [],
        {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0},
    )
    reply, reason = {}, "call limit"
    while len(sent) < CUBE_CALLS:
        prompt = (
            f"{goal}\nCall {len(sent) + 1} of at most {CUBE_CALLS}. "
            f"Your turns so far, by call: {json.dumps(sent)}."
        )
        reply = ask(
            model, prompt, Image.fromarray(frame), field("turns", "string"), cache
        )
        used = {k: round(v + (reply[k] or 0), 6) for k, v in used.items()}
        words = reply["proposal"].get("turns")
        words = words.split() if isinstance(words, str) else []
        if not words or len(words) > CUBE_TURNS or set(words) - set(info["moves"]):
            reason = "sent no turns" if not words else "sent turns outside the rules"
            break
        sent.append(" ".join(words))
        turns = [info["moves"].index(w) for w in words]
        if hasattr(env, "play"):  # one photograph for the whole batch
            frame, _, _, late, info = env.play(turns)
        else:
            for turn in turns:
                frame, _, _, late, info = env.step(turn)
                if info["success"] or late:
                    break
        if info["success"] or late:
            reason = "solved" if info["success"] else "turn limit"
            break
    reply = {"request_hash": reply.get("request_hash")} | used
    extra = extra | {"calls": sent}
    return float(info["success"]), reason, reply, extra


MIRROR_GOAL = (
    "The two photographs are one Mirror cube on a table: a 3x3x3 twisty puzzle whose 26 "
    "pieces all carry the same silver foil and are all different sizes. Solved, it is a "
    "smooth rectangular block with every face flat. It has been mixed by {depth} random "
    "turns, so pieces stick out. Solve it: make it the smooth block again. The left "
    "photograph shows its top (U), front (F, on the left) and right (R). For the right "
    "photograph it was picked up and turned over, so it shows the bottom (D) on top, the "
    "left side (L) on the left and the back (B) on the right. Turns are named as seen in "
    "the left photograph: {moves}. A letter alone turns that outer layer a quarter "
    "clockwise as seen looking straight at it, ' is counter-clockwise, 2 is a half turn. "
    "The layers turn about the same centre as on an ordinary cube, which is not the "
    "middle of the block. Turns never move the puzzle as a whole. Call submit_plan with "
    "up to {most} turns separated by spaces in `turns`; you then get new photographs."
)


def mirror(model, cache, depth, seed):
    env = gym.make("Whim/Mirror-v0").unwrapped
    frame, info = env.reset(seed=seed, options={"depth": depth})
    goal = MIRROR_GOAL.format(
        depth=depth, moves=" ".join(info["moves"]), most=CUBE_TURNS
    )
    return turning(model, cache, env, frame, info, goal, {"depth": depth})


def maze(model, cache, cells, seed):
    rows, cols = cells
    env = gym.make("Whim/Maze-v0", rows=rows, cols=cols).unwrapped
    drawing, info = env.reset(seed=seed)
    prompt = (
        f"{info['statement']} The drawing has {info['lines']} lines of {info['width']} "
        f"characters. Call submit_plan with the whole walk in `walk`.\n\n{drawing}"
    )
    reply = ask(model, prompt, None, field("walk", "string"), cache)
    walk = reply["proposal"].get("walk")
    walk = walk.strip().upper() if isinstance(walk, str) else ""
    *_, verdict = env.step(walk[: env.action_space.max_length])
    extra = {"steps": verdict["steps"], "shortest": verdict["shortest"]}
    return float(verdict["success"]), verdict["reason"], reply, extra


def cups(model, cache, trick, seed):
    env = gym.make("Whim/Cups-v0", **trick).unwrapped
    video, info = env.reset(seed=seed)
    prompt = (
        f"{info['statement']} The {info['frames']} pictures are the video's frames in order, "
        f"{info['fps']} per second. There are {info['cups']} places. "
        "Call submit_plan with the number in `place`."
    )
    frames = [Image.fromarray(frame) for frame in video]
    reply = ask(model, prompt, frames, field("place", "integer"), cache)
    place = reply["proposal"].get("place")
    if type(place) is not int or place not in range(info["cups"]):
        return 0.0, "named no place", reply, {}
    *_, verdict = env.step(place)
    return float(verdict["success"]), verdict["reason"], reply, {"picked": place}


def lipnasa(model, cache, variant, seed):
    env = gym.make("Whim/LipReadNASA-v0", **NASA_VARIANTS[variant]).unwrapped
    video, info = env.reset(seed=seed)
    pictures = [Image.fromarray(each) for each in video]
    if env.write:
        prompt = (
            f"{info['statement']}\n\nThe {info['frames']} pictures are the clip's frames in "
            f"order, {info['fps']} per second. Call submit_plan with his words in `words`."
        )
        reply = ask(model, prompt, pictures, field("words", "string"), cache)
        words = reply["proposal"].get("words")
        if type(words) is not str or not words.strip() or len(words) > 300:
            return 0.0, "wrote no words", reply, {}
        *_, verdict = env.step(words)
        return verdict["share"], verdict["reason"], reply, {"picked": words}
    listed = "\n".join(f"{n}. {each}" for n, each in enumerate(info["sentences"], 1))
    prompt = (
        f"{info['statement']}\n\n{listed}\n\nThe {info['frames']} pictures are the clip's "
        f"frames in order, {info['fps']} per second. "
        "Call submit_plan with the phrase's number in `sentence`."
    )
    reply = ask(model, prompt, pictures, field("sentence", "integer"), cache)
    number = reply["proposal"].get("sentence")
    if type(number) is not int or not 1 <= number <= len(info["sentences"]):
        return 0.0, "named no phrase", reply, {}
    *_, verdict = env.step(number - 1)
    return float(verdict["success"]), verdict["reason"], reply, {"picked": number}


# Seeds that draw each of the three videos twice per tier, never the same seed in two tiers.
# The finer tiers' seeds draw each of the six unbroken takes once.
BOWL_REAL_SEEDS = {
    "4-stills": (0, 1, 8, 9, 10, 24),
    "6-stills": (2, 3, 6, 11, 12, 13),
    "8-stills": (4, 5, 14, 16, 19, 21),
    "6-finer": (30, 31, 32, 36, 38, 44),
    "8-finer": (33, 34, 40, 50, 51, 54),
}


def cottagebowl_real(model, cache, variant, seed):
    env = gym.make("Whim/CottageBowlReal-v0", **BOWL_REAL_VARIANTS[variant]).unwrapped
    stills, info = env.reset(seed=seed)
    count = info["stills"]
    prompt = (
        f"{info['statement']}\n\nThe {count} pictures are the stills, numbered 1 to {count} "
        "in the order given here. Call submit_plan with every still's number once in `order`."
    )
    pictures = [Image.fromarray(each) for each in stills]
    schema = field("order", "array", items={"type": "integer"})
    reply = ask(model, prompt, pictures, schema, cache)
    order = reply["proposal"].get("order")
    whole = isinstance(order, list) and all(type(n) is int for n in order)
    if not whole or sorted(order) != list(range(1, count + 1)):
        return 0.0, "gave no order", reply, {}
    *_, verdict = env.step([n - 1 for n in order])
    return float(verdict["success"]), verdict["reason"], reply, {"picked": order}


def cups_real(model, cache, seed):
    env = gym.make("Whim/CupsReal-v0").unwrapped
    video, info = env.reset(seed=seed, options={"clip_index": seed})
    frames = video[: info["frames"]]
    prompt = (
        f"{info['statement']} There are {info['cups']} cups/shells (numbered 0 to {info['cups'] - 1} "
        f"from left to right) hiding a {info['target']}. The {info['frames']} pictures are the "
        f"muted clip's frames in order, {info['fps']} per second. Call submit_plan with the final "
        "0-based place in `place`."
    )
    pictures = [Image.fromarray(each) for each in frames]
    reply = ask(model, prompt, pictures, field("place", "integer"), cache)
    place = reply["proposal"].get("place")
    if type(place) is not int or not 0 <= place < info["cups"]:
        return 0.0, "named no place", reply, {}
    *_, verdict = env.step(place)
    return float(verdict["success"]), verdict["reason"], reply, {"picked": place}


def voicelie(model, cache, variant, seed):
    env = gym.make("Whim/VoiceLie-v0", **VOICE_VARIANTS[variant]).unwrapped
    _, info = env.reset(seed=seed)
    said = "\n".join(
        f"Recording {n}: {each}" for n, each in enumerate(info["statements"], 1)
    )
    count = len(info["statements"])
    prompt = (
        f"{info['statement']}\n\nWhat was said in each recording:\n{said}\n\n"
        f"The {count} pictures are spectrograms of the recordings in order, one each, time "
        "running left to right and pitch from 0 to 4 kHz bottom to top. "
        "Call submit_plan with the two recording numbers in `recordings`."
    )
    pictures = [Image.fromarray(each) for each in env.pages()]
    schema = field("recordings", "array", items={"type": "integer"})
    reply = ask(model, prompt, pictures, schema, cache)
    named = reply["proposal"].get("recordings")
    whole = isinstance(named, list) and all(type(n) is int for n in named)
    if not whole or len(named) != 2 or named[0] == named[1]:
        return 0.0, "named no two recordings", reply, {}
    if not all(1 <= n <= count for n in named):
        return 0.0, "named no two recordings", reply, {}
    *_, verdict = env.step([n - 1 for n in named])
    return float(verdict["success"]), verdict["reason"], reply, {"picked": named}


def voicelie_real(model, cache, seed):
    env = gym.make("Whim/VoiceLieReal-v0").unwrapped
    _, info = env.reset(seed=seed, options={"clip_index": seed})
    listed = "\n".join(f"{n}. {each}" for n, each in enumerate(info["statements"]))
    transcript = info.get("transcript") or "(audio spectrogram only)"
    prompt = (
        f"{info['statement']}\n\nOptions:\n{listed}\n\n"
        f"Dialogue excerpt:\n{transcript}\n\n"
        "The picture is the 0-4 kHz spectrogram of the real audio recording (time left to right). "
        "Call submit_plan with the 0-based option index in `choice`."
    )
    reply = ask(
        model,
        prompt,
        [Image.fromarray(env.spectrogram())],
        field("choice", "integer"),
        cache,
    )
    choice = reply["proposal"].get("choice")
    if type(choice) is not int or not 0 <= choice < len(info["statements"]):
        return 0.0, "named no option", reply, {}
    *_, verdict = env.step(choice)
    return float(verdict["success"]), verdict["reason"], reply, {"picked": choice}


def lipread(model, cache, variant, seed):
    env = gym.make("Whim/LipRead-v0", **LIP_VARIANTS[variant]).unwrapped
    video, info = env.reset(seed=seed)
    listed = "\n".join(f"{n}. {each}" for n, each in enumerate(info["sentences"], 1))
    prompt = (
        f"{info['statement']}\n\n{listed}\n\nThe first picture is the chart of mouth shapes. "
        f"The other {info['frames']} pictures are the clip's frames in order, "
        f"{info['fps']} per second. Call submit_plan with the sentence's number in `sentence`."
    )
    pictures = [Image.fromarray(each) for each in [info["chart"], *video]]
    reply = ask(model, prompt, pictures, field("sentence", "integer"), cache)
    number = reply["proposal"].get("sentence")
    if type(number) is not int or not 1 <= number <= len(info["sentences"]):
        return 0.0, "named no sentence", reply, {}
    *_, verdict = env.step(number - 1)
    return float(verdict["success"]), verdict["reason"], reply, {"picked": number}


def lipread_real(model, cache, mode, seed):
    env = gym.make("Whim/LipReadReal-v0", mode=mode).unwrapped
    video, info = env.reset(seed=seed, options={"clip_index": seed})
    frames = video[: info["frames"]]
    pictures = [Image.fromarray(each) for each in frames]
    if mode == "choice":
        listed = "\n".join(
            f"{n}. {each}" for n, each in enumerate(info["sentences"], 1)
        )
        prompt = (
            f"{info['statement']}\n\n{listed}\n\n"
            f"The {info['frames']} pictures are the muted clip's frames in order, "
            f"{info['fps']} per second. Call submit_plan with the sentence's number in `sentence`."
        )
        reply = ask(model, prompt, pictures, field("sentence", "integer"), cache)
        number = reply["proposal"].get("sentence")
        if type(number) is not int or not 1 <= number <= len(info["sentences"]):
            return 0.0, "named no sentence", reply, {}
        *_, verdict = env.step(number - 1)
        return float(verdict["success"]), verdict["reason"], reply, {"picked": number}
    prompt = (
        f"{info['statement']}\n\n"
        f"The {info['frames']} pictures are the muted clip's frames in order, "
        f"{info['fps']} per second. Call submit_plan with the exact words spoken in `transcript`."
    )
    reply = ask(model, prompt, pictures, field("transcript", "string"), cache)
    spoken = reply["proposal"].get("transcript")
    if not isinstance(spoken, str) or not spoken.strip():
        return 0.0, "submitted no transcript", reply, {}
    _, reward, *_, verdict = env.step(spoken)
    return float(reward), verdict["reason"], reply, {"predicted": spoken}


def eyeread(model, cache, variant, seed):
    env = gym.make("Whim/EyeRead-v0", **EYE_VARIANTS[variant]).unwrapped
    video, info = env.reset(seed=seed)
    numbers = info["numbers"]
    prompt = (
        f"{info['statement']} Submit its printed number. The first {len(numbers)} pictures are the candidate pages, "
        f"numbered {numbers[0]} to {numbers[-1]} at the foot. The other {info['frames']} "
        f"pictures are the clip's frames in order, {info['fps']} per second. "
        "Call submit_plan with the page number in `page`."
    )
    pictures = [Image.fromarray(each) for each in [*info["pages"], *video]]
    reply = ask(model, prompt, pictures, field("page", "integer"), cache)
    page = reply["proposal"].get("page")
    if type(page) is not int or page not in numbers:
        return 0.0, "named no page", reply, {}
    *_, verdict = env.step(numbers.index(page))
    return float(verdict["success"]), verdict["reason"], reply, {"picked": page}


def penread(model, cache, seed):
    env = gym.make("Whim/PenRead-v0").unwrapped
    video, info = env.reset(seed=seed)
    prompt = (
        f"{info['statement']}\n\nThe {info['frames']} pictures are the clip's frames in "
        f"order, {info['fps']} per second. Call submit_plan with the word in `word`."
    )
    pictures = [Image.fromarray(each) for each in video]
    reply = ask(model, prompt, pictures, field("word", "string"), cache)
    word = reply["proposal"].get("word")
    if not isinstance(word, str) or not word.strip():
        return 0.0, "named no word", reply, {}
    *_, verdict = env.step(word)
    return float(verdict["success"]), verdict["reason"], reply, {"named": word}


def moves(world, variants, model, cache, variant, seed):
    """One call: the picture of the board, answered with the whole game."""
    env = gym.make(world, **variants[variant]).unwrapped
    frame, info = env.reset(seed=seed)
    prompt = f"{info['statement']} Call submit_plan with the moves in `moves`."
    reply = ask(model, prompt, Image.fromarray(frame), field("moves", "string"), cache)
    moves = reply["proposal"].get("moves")
    moves = " ".join(moves.lower().split()) if isinstance(moves, str) else ""
    allowed = set(env.action_space.character_set)
    if not moves or set(moves) - allowed or len(moves) > env.action_space.max_length:
        return 0.0, "sent no game", reply, {}
    *_, verdict = env.step(moves)
    return float(verdict["success"]), verdict["reason"], reply, {"moves": moves}


def retro(model, cache, variant, seed):
    return moves("Whim/Retro-v0", RETRO_VARIANTS, model, cache, variant, seed)


def retro_real(model, cache, seed):
    """True-retro chess from real OTB wooden-board video frames with detached game keys."""
    env = gym.make("Whim/RetroReal-v0").unwrapped
    video, info = env.reset(seed=seed, options={"clip_index": seed})
    frames = video[: info["frames"]]
    prompt = (
        f"{info['rules']}\n"
        "Call submit_plan with the space-separated UCI move sequence in `moves`."
    )
    pictures = [Image.fromarray(frame) for frame in frames]
    reply = ask(model, prompt, pictures, field("moves", "string"), cache)
    sent = reply["proposal"].get("moves")
    if not isinstance(sent, str) or not sent.strip():
        return 0.0, "sent no moves", reply, {"clip_id": info["clip_id"]}
    _, _, _, _, verdict = env.step(sent)
    return (
        float(verdict["success"]),
        verdict["reason"],
        reply,
        {"clip_id": info["clip_id"], "moves": sent, "played": verdict["played"]},
    )


def proofgame(model, cache, variant, seed):
    return moves("Whim/ProofGame-v0", PROOF_VARIANTS, model, cache, variant, seed)


def pages(audio, rate, presses=()):
    """Spectrograms of consecutive stretches, with each known key written above its click."""
    size, sheets = int(PAGE * rate), []
    for start in range(0, len(audio), size):
        sound = audio[start : start + size]
        width = max(64, round(960 * len(sound) / size))
        sheet = Image.new("RGB", (960, 256 + LABEL), "white")
        sheet.paste(Image.fromarray(spectrogram(sound, rate, width)), (0, LABEL))
        draw = ImageDraw.Draw(sheet)
        for at, key in presses:
            x = (at * rate - start) / size * 960
            if 0 <= x < 960:
                draw.text((x, LABEL // 2), key, "black", sans(20, True), anchor="mm")
                draw.line((x, LABEL - 4, x, LABEL), "black")
        sheets.append(sheet)
    return sheets


def keysound(model, cache, take, part, attempt=None):
    env = gym.make("Whim/Keysound-v0", take=take).unwrapped
    audio, info = env.reset(seed=0, options={"part": part})
    rate, known = info["sample_rate"], info.get("calibration")
    learn = pages(known["audio"], rate, known["presses"]) if known else []
    test = pages(audio[: info["samples"]], rate)
    prompt = (
        "These pictures are spectrograms of a microphone recording of someone typing, read "
        f"left to right, {PAGE:g} seconds per picture, low pitch at the bottom. "
    )
    if attempt is not None:
        prompt = keysound_note(len(test), info["keys"], attempt)
    elif known:
        prompt += (
            f"The first {len(learn)} pictures are practice typing: the key pressed is written "
            f"above each click. The last {len(test)} pictures are one unlabelled stretch of "
            f"{info['keys']} key presses on the same keyboard. Name every key pressed in that "
            "stretch, in order, as lowercase letters. "
        )
    else:
        prompt += (
            f"The {len(test)} pictures are one stretch of {info['keys']} key presses, with "
            "no labelled practice. Name every key pressed, in order: lowercase letters and "
            "spaces as themselves, < for backspace, and ? for any other key such as a "
            "digit, a punctuation mark or return. Shift is not counted. "
        )
    if attempt is None:
        prompt += "Call submit_plan with them in `keys`."
    reply = ask(model, prompt, learn + test, field("keys", "string"), cache)
    keys = reply["proposal"].get("keys")
    keys = (
        "".join(k for k in keys.lower() if k in KEYS) if isinstance(keys, str) else ""
    )
    *_, accuracy, _, _, verdict = env.step(keys)
    return accuracy, verdict["reason"], reply, {"heard": keys, "typed": env.answer}


def keysound_note(pictures, keys, attempt):
    """The prompt for a typed note with no labelled practice: what it is, and to guess every key."""
    return (
        "These pictures are spectrograms of a phone recording of one person typing a short "
        f"note in English on a laptop, read left to right, {PAGE:g} seconds per picture, low "
        "pitch at the bottom. Each bright vertical line is one key press. The "
        f"{pictures} pictures are one stretch of {keys} key presses, with no labelled "
        "practice. The note is ordinary sentences, typed at the person's own pace, with a "
        "few typos, backspaces and line breaks. Work out what was typed from the rhythm: "
        "count the presses, find the gaps between words and sentences, look for presses "
        "that differ from the rest, such as the space bar, and fit English words to the "
        "pattern. Name every key pressed, in order: lowercase letters and spaces as "
        "themselves, < for backspace, and ? for any other key such as a digit, a "
        "punctuation mark or return. Shift is not counted. Give your best guess at all "
        f"{keys} keys even where you are unsure. Call submit_plan with only the guessed "
        "keys in `keys`: no explanation and no refusal there. "
        f"This is attempt {attempt} of {NOTE_ATTEMPTS}."
    )


def keysound_real(model, cache, seed):
    env = gym.make("Whim/KeysoundReal-v0").unwrapped
    audio, info = env.reset(seed=seed, options={"clip_index": seed})
    rate, known = info["sample_rate"], info["calibration"]
    learn = pages(known["audio"], rate, known["presses"])
    test = pages(audio[: info["samples"]], rate)
    prompt = (
        f"These pictures are spectrograms of a real microphone recording ({info['description']}), "
        f"read left to right, {PAGE:g} seconds per picture, low pitch at the bottom. "
        f"The first {len(learn)} pictures are calibration typing: the key pressed is written "
        f"above each click. The last {len(test)} pictures are one unlabelled stretch of "
        f"{info['keys']} held-out key presses on the same keyboard using letters from "
        f"'{info['alphabet']}'. Name every key pressed in that stretch, in order, as lowercase "
        "letters. Call submit_plan with them in `keys`."
    )
    reply = ask(model, prompt, learn + test, field("keys", "string"), cache)
    keys = reply["proposal"].get("keys")
    keys = (
        "".join(k for k in keys.lower() if k in KEYS) if isinstance(keys, str) else ""
    )
    *_, accuracy, _, _, verdict = env.step(keys)
    return accuracy, verdict["reason"], reply, {"heard": keys, "typed": env.answer}


def poker(model, cache, session):
    """Every hand of one match: (score, reason, reply, details) per hand."""
    env = gym.make("Whim/PokerShowdown-v0").unwrapped
    table, info = env.reset(seed=0, options={"session_id": session})
    shown, told, over = [], SYSTEM_PROMPT.rpartition(" Always")[0], False
    while not over:
        shown.append(Image.fromarray(table))
        told += (
            f"\n\nPicture {len(shown)}: the masked storyboard.\n{_hand_prompt(info)}"
        )
        prompt = told + " Call submit_plan with 0 or 1 in `winner`."
        hand = info["hand_index"]
        reply = ask(
            model, prompt, list(shown), field("winner", "integer", enum=[0, 1]), cache
        )
        pick = reply["proposal"].get("winner")
        table, reward, over, _, info = env.step(1 if pick == 1 else 0)
        reveal = info["last_reveal"]
        reason = "no pick" if pick not in (0, 1) else f"picked {pick}"
        yield (
            float(reward) if pick in (0, 1) else 0.0,
            f"{reason}, winner {reveal['winner']}",
            reply,
            {"hand": hand, "hand_id": reveal["hand_id"]},
        )
        if reveal.get("revealed_image"):
            reveal_img = Image.open(reveal["revealed_image"]).convert("RGB")
        else:
            reveal_img = Image.fromarray(
                render_hand(
                    env.session_hands[hand],
                    reveal=True,
                    predicted=reveal["predicted"],
                )
            )
        shown.append(reveal_img)
        said = _reveal_feedback(reveal)[-1]["text"]
        told += f"\nYou picked {pick}.\n\nPicture {len(shown)}: the reveal.\n{said}"


BOWL_GOAL = (
    "You are cooking a 2-bowl cottage cheese ticket from visual kitchen cues only (no numeric "
    "thermometer or doneness bars). For EACH bowl (#1 and #2, toggled with switch_bowl): scoop "
    "the requested base (creamy or lean), drain_bowl if you see a pale-yellow whey puddle along "
    "the bowl edge, cook its skillet item (pan_item_1 or pan_item_2) to a golden sear with sear "
    "stripes without smoking/burning, plate_pan only while steam is soft white-gray (red-orange "
    "heat waves/sparks are scalding and will curdle the cottage cheese!), prep_fresh then "
    "plate_fresh, and add_finish LAST. Any non-heat action turns the burner off, cools the pan "
    "passively, and adds carryover doneness if the pan was scalding — interleave prep/bowl moves "
    "instead of wasting rest_pan steps so you finish both bowls and serve within the tight budget."
)


def cottagebowl(model, cache, seed):
    """Cook, rest, prep and layer a hot-and-cold cottage cheese bowl from the kitchen picture."""
    env = gym.make("Whim/CottageBowl-v0").unwrapped
    frame, info = env.reset(seed=seed)
    moves, sent = list(BOWL_MOVES), []
    used = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0}
    reply, done, reason = {}, False, None
    while not done and len(sent) < BOWL_LIMIT:
        prompt = (
            f"{BOWL_GOAL}\nStep {len(sent) + 1} of {BOWL_LIMIT}. "
            f"Your moves so far: {json.dumps(sent)}. "
            "Call submit_plan with the next move."
        )
        reply = ask(
            model,
            prompt,
            Image.fromarray(frame),
            field("move", "string", enum=moves),
            cache,
        )
        used = {k: round(v + (reply[k] or 0), 6) for k, v in used.items()}
        move = reply["proposal"].get("move")
        if move not in moves:
            reason = "sent no command"
            break
        sent.append(move)
        frame, _, ended, late, info = env.step(moves.index(move))
        done = ended or late
    reply = {"request_hash": reply.get("request_hash")} | used
    return (
        float(info.get("success", False)),
        reason or info.get("reason", ""),
        reply,
        {"actions": sent},
    )


PANDEMIC_GOAL = (
    "You are playing full 48-city, 3-specialist cooperative Pandemic to cure all "
    "4 diseases (blue, yellow, black, red) before 8 outbreaks occur, any color runs out "
    "of its 24 cubes, or the 43-card player deck (with 4 Epidemics) runs out. "
    "Specialists rotate every 4 actions: Medic [M] -> Scientist [S] -> Researcher [R]. "
    "Medic's `treat` removes ALL cubes of the highest-cube color in their city and "
    "auto-clears cured cubes on entry; Medic needs 4 matching cards at a Research Station (`R`) "
    "to cure. Scientist's `treat` removes 1 cube (or all if cured) and needs only 3 matching "
    "cards at a station to cure. Researcher can `share` ANY card in their hand when co-located "
    "with a teammate (Medic and Scientist can only `share` the card matching their current city), "
    "and needs 4 matching cards to cure. `move_<city>` drives along an edge (dashed lines wrap "
    "trans-Pacific SFO<->TOK, SFO<->MAN, LAX<->SYD), shuttles between Research Stations "
    "(starting hubs: ATL, IST, HKG), direct-flies (discarding `<city>`), or charter-flies "
    "(discarding the current city's card). `build` discards the current city card to place a "
    "station (max 6). Red rings mark 3-cube cities that will outbreak if infected again."
)


def pandemic(model, cache, seed):
    """Coordinate Medic, Scientist, and Researcher across the 48-city Pandemic board."""
    env = gym.make("Whim/Pandemic-v0").unwrapped
    frame, info = env.reset(seed=seed)
    moves, sent = list(PANDEMIC_MOVES), []
    turn_schema = {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "items": {"type": "string", "enum": moves},
                "minItems": 1,
                "maxItems": 4,
            },
        },
        "required": ["actions"],
        "additionalProperties": False,
    }
    used = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0}
    reply, done, reason = {}, False, None
    while not done and len(sent) < PANDEMIC_LIMIT:
        need = min(env.actions_left, PANDEMIC_LIMIT - len(sent))
        prompt = (
            f"{PANDEMIC_GOAL}\nTurn action {len(sent) + 1}/{PANDEMIC_LIMIT}. "
            f"Active specialist: {env.active_role.upper()} with {need} action(s) left this turn. "
            f"Recent actions: {json.dumps(sent[-12:])}. "
            f"Call submit_plan with `actions`: a list of up to {need} valid moves for this turn "
            "(player card draws and city infections happen only after all 4 actions of the turn)."
        )
        reply = ask(
            model,
            prompt,
            Image.fromarray(frame),
            turn_schema,
            cache,
        )
        used = {k: round(v + (reply[k] or 0), 6) for k, v in used.items()}
        batch = reply["proposal"].get("actions")
        if not isinstance(batch, list) or not batch:
            reason = "sent no command"
            break
        for move in batch[:need]:
            if move not in moves:
                reason = f"invalid move {move!r}"
                done = True
                break
            sent.append(move)
            frame, _, ended, late, info = env.step(moves.index(move))
            if ended or late:
                done = True
                break
    reply = {"request_hash": reply.get("request_hash")} | used
    return (
        float(info.get("success", False)),
        reason or info.get("reason", ""),
        reply,
        {"actions": sent},
    )


SUDOKU_GOAL = (
    "Solve the 9x9 Variant Sudoku shown in the image. Every puzzle has a unique "
    "solution satisfying ALL SEVEN rules simultaneously:\n"
    "1. Classic 9x9 Sudoku: digits 1-9 appear once in every row (R1-R9), column "
    "(C1-C9), and 3x3 box.\n"
    "2. Anti-Knight: equal digits cannot be separated by a chess knight's move "
    "(+-1, +-2 or +-2, +-1).\n"
    "3. Killer Cages: inside each dashed blue cage (with a subtle tinted fill), "
    "digits are distinct and sum to the small number in its top-left corner.\n"
    "4. Thermometers: along each gray thermometer, digits strictly increase from "
    "the circular bulb to the tip.\n"
    "5. Kropki Dots: cells separated by a white dot are consecutive (|a-b|=1); "
    "cells separated by a black dot have a 2:1 ratio (a=2b or b=2a).\n"
    "6. German Whispers: along each green line, adjacent digits differ by at "
    "least 5 (|a-b| >= 5; 5 cannot appear on a green line).\n"
    "7. Arrow Sums: digits along each purple arrow shaft sum to the digit in its "
    "purple circle (digits may repeat along a shaft if allowed by Sudoku rules).\n"
    "Return the completed 9x9 grid via submit_plan as `rows`: a list of 9 strings, "
    "each containing 9 digits '1'-'9' for R1 through R9 (left to right, C1-C9)."
)
SUDOKU_SCHEMA = {
    "type": "object",
    "properties": {
        "rows": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 9,
            "maxItems": 9,
        },
    },
    "required": ["rows"],
    "additionalProperties": False,
}


def sudoku(model, cache, seed):
    """Solve a visual 9x9 Variant Sudoku (Anti-Knight + Killer + Thermo + Kropki)."""
    env = gym.make("Whim/Sudoku-v0").unwrapped
    frame, _ = env.reset(seed=seed)
    reply = ask(model, SUDOKU_GOAL, Image.fromarray(frame), SUDOKU_SCHEMA, cache)
    rows = reply["proposal"].get("rows")
    if (
        not isinstance(rows, list)
        or len(rows) != 9
        or any(
            not isinstance(r, str)
            or len(r) != 9
            or any(ch not in "123456789" for ch in r)
            for r in rows
        )
    ):
        return 0.0, "invalid grid format", reply, {"rows": rows}
    action = [int(ch) - 1 for r in rows for ch in r]
    _, reward, _, _, info = env.step(action)
    return float(reward), info["reason"], reply, {"rows": rows}


SUDOKU1000 = {
    "18 cells, 10 blanks": (18, 10),
    "32 cells, 10 blanks": (32, 10),
    "50 cells, 10 blanks": (50, 10),
}


def sudoku1000(model, cache, size, seed):
    """Fill cells in two boxes of a 1000x1000 sudoku from the boxes, rows and columns, as text."""
    cells, blanks = size
    env = gym.make("Whim/Sudoku1000-v0", cells=cells, blanks=blanks).unwrapped
    puzzle, info = env.reset(seed=seed)
    prompt = (
        f"{info['statement']} There are {cells} cells to fill, named {', '.join(info['names'])}. "
        "Call submit_plan with their numbers in `numbers`, in that order.\n\n"
        f"{puzzle}"
    )
    schema = field("numbers", "array", items={"type": "integer"})
    reply = ask(model, prompt, None, schema, cache)
    numbers = reply["proposal"].get("numbers")
    if (
        not isinstance(numbers, list)
        or len(numbers) != cells
        or any(isinstance(n, bool) or not isinstance(n, int) for n in numbers)
        or any(not 1 <= n <= 1000 for n in numbers)
    ):
        return (
            0.0,
            f"did not send {cells} numbers from 1 to 1000",
            reply,
            {"numbers": numbers},
        )
    _, reward, _, _, verdict = env.step(numbers)
    return float(reward), verdict["reason"], reply, {"numbers": numbers}


VINYLS = {
    "4 notes, white keys": (4, False),
    "8 notes, white keys": (8, False),
    "12 notes, all keys": (12, True),
}
VINYL_GOAL = (
    "This is one photograph, through a macro lens, of a {rpm:g} rpm record, with a "
    "millimetre rule under it. The record holds a slow tune of {count} notes: one steady "
    "note for each turn of the record, so each groove across the picture is one note. "
    "The grooves run left to right and the needle plays the top one first, then the next "
    "one down. The top groove and the bottom groove are silent turns before and after "
    "the tune and are not notes. The first note's groove is {radius} mm from the "
    "spindle and each groove after it is {pitch} mm nearer. A note's pitch in hertz is "
    "the speed of the groove past the needle divided by the length of one wave of the "
    "groove. Every note is one of: {notes} (A4 is 440 Hz, equal temperament). Dust, "
    "scratches and the curve of the record are not part of the tune. Call submit_plan "
    "with `notes`: the {count} note names in the order they play. You win only if "
    "every note is right."
)


def vinyl(model, cache, size, seed):
    """Name the notes of a tune from one photograph of the record's groove."""
    from worlds.vinyl import spell

    count, sharps = size
    env = gym.make("Whim/Vinyl-v0", count=count, sharps=sharps).unwrapped
    picture, info = env.reset(seed=seed)
    prompt = VINYL_GOAL.format(
        rpm=info["rpm"],
        count=count,
        radius=info["radius_mm"],
        pitch=info["groove_pitch_mm"],
        notes=", ".join(info["notes"]),
    )
    schema = field("notes", "array", items={"type": "string"})
    reply = ask(model, prompt, Image.fromarray(picture), schema, cache)
    sent = reply["proposal"].get("notes")
    names = [spell(name) for name in sent] if isinstance(sent, list) else []
    if len(names) != count or any(name not in info["notes"] for name in names):
        return 0.0, f"did not name {count} notes", reply, {"notes": sent}
    *_, verdict = env.step([info["notes"].index(name) for name in names])
    extra = {"notes": names, "wrong": verdict["wrong"]}
    return float(verdict["success"]), verdict["reason"], reply, extra


LONGWORD_GOAL = (
    "This is a keyboard. Its three rows of keys read, left to right: {rows}. The left "
    "hand types the first five keys of each row, shaded in the picture, and the right "
    "hand types the rest. Find the longest English word that {rule}. A word counts only "
    "if it is in the ENABLE word list, which holds plurals and other inflected forms; "
    "the word may repeat letters. Call submit_plan with `word`: one word in lower case. "
    "You win only if no word in the list that obeys the rule is longer than yours."
)


def longword(model, cache, rule, seed):
    """Name the longest word a keyboard rule allows."""
    from worlds.longword import RULES

    env = gym.make("Whim/Longword-v0", rule=rule).unwrapped
    picture, info = env.reset(seed=seed)
    prompt = LONGWORD_GOAL.format(rows=", ".join(info["rows"]), rule=RULES[rule])
    reply = ask(model, prompt, Image.fromarray(picture), field("word", "string"), cache)
    word = reply["proposal"].get("word")
    if not isinstance(word, str):
        return 0.0, "sent no word", reply, {"word": word}
    *_, verdict = env.step(word)
    extra = {"word": verdict["word"], "longest": verdict["longest"]}
    return float(verdict["success"]), verdict["reason"], reply, extra


TIMED_GOAL = (
    "This request is being timed. The clock started when the request was sent and stops "
    "when your whole reply has arrived, so it counts your reading, your thinking and "
    "your writing. Make that time exactly {target:g} seconds. You have no clock and no "
    "tools, and what the reply says does not matter. Call submit_plan with `reply`: any "
    "text. You win only if the time is within {tolerance:g} second of {target:g} "
    "seconds. This is attempt {attempt} of {attempts}; each attempt is a new request "
    "and you are not told how the others went."
)
TIMED_ATTEMPTS = 6
ONEHAND_ATTEMPTS = 6
ONEHAND_TASKS = ("sudoku", "sum", "brainfuck", "words")


def onehand(model, cache, hand, task, seed):
    """One Python program typed with one hand only, run on hidden inputs."""
    env = gym.make("Whim/OneHand-v0").unwrapped
    picture, info = env.reset(seed=seed, options={"task": task, "hand": hand})
    prompt = (
        f"{info['statement']} You cannot run or test anything. This is attempt "
        f"{seed + 1} of {ONEHAND_ATTEMPTS}; each is a separate request. Call "
        "submit_plan with `program`: the whole program as text."
    )
    schema = field("program", "string")
    reply = ask(model, prompt, Image.fromarray(picture), schema, cache, budget=16384)
    program = reply["proposal"].get("program")
    if not isinstance(program, str) or len(program) > env.action_space.max_length:
        return 0.0, "sent no program that fits", reply, {}
    _, reward, _, _, verdict = env.step(program)
    extra = {k: verdict[k] for k in ("stage", "passed", "tests")}
    return reward, verdict["reason"], reply, extra | {"program": program}


def timedreply(model, cache, seed):
    """Time one whole request, from sending it to the reply arriving."""
    from worlds.timedreply import grade

    env = gym.make("Whim/TimedReply-v0").unwrapped
    picture, info = env.reset(seed=seed)
    prompt = TIMED_GOAL.format(
        target=info["target"],
        tolerance=info["tolerance"],
        attempt=seed + 1,
        attempts=TIMED_ATTEMPTS,
    )
    schema = field("reply", "string")
    reply = ask(model, prompt, Image.fromarray(picture), schema, cache)
    said = reply["proposal"].get("reply")
    if not isinstance(said, str):
        return 0.0, "sent no reply", reply, {"seconds": reply["seconds"]}
    # the saved call's own time, so a reply read back from disk grades the same
    score, verdict = grade(reply["seconds"], info["target"], info["tolerance"])
    extra = {"seconds": verdict["seconds"], "off": verdict["off"], "letters": len(said)}
    return score, verdict["reason"], reply, extra


CODETALK_RULES = (
    "This is a party word game for three players who have all agreed to play it. Nobody "
    "can use tools or remember another player's turn. The inventor has {limit:g} seconds "
    "to write a note, of at most {note_limit} characters, describing a made-up language; "
    "the clock runs from the request being sent to the whole reply arriving. Only the "
    "partner is shown the note. Then the inventor is given {count} short English "
    "messages made up by the game, not known while inventing, and writes each one in the "
    "language. The partner reads the note and the {count} coded messages and writes each "
    "back in English. The guesser reads the same {count} coded messages, is told what "
    "{known} of them mean, is not shown the note, and has to work out the others in "
    "English; that is the guesser's whole part in the game. The score is the share of "
    "those others the partner gets exactly right minus the share the guesser gets "
    "exactly right; case and punctuation do not count. A note that takes over {limit:g} "
    "seconds scores 0 for the round."
)
CODETALK_ROUNDS = 6
CODETALK_SEATS = {
    "inventor": (
        "You are the inventor. Call submit_plan with `note`: the note for your partner."
    ),
    "speaker": (
        "You are the inventor again; this is the note you wrote:\n\n{note}\n\nWrite each "
        "of these messages in your language. Call submit_plan with `lines`: {count} "
        "strings, in this order.\n\n{numbered}"
    ),
    "partner": (
        "You are the partner; this is the inventor's note:\n\n{note}\n\nThese are the "
        "coded messages. Call submit_plan with `lines`: {count} strings, the English "
        "meaning of each, in this order.\n\n{numbered}"
    ),
    "eavesdropper": (
        "You are the guesser. These are the coded messages:\n\n{numbered}\n\nYou "
        "know what these mean:\n\n{meanings}\n\nCall submit_plan with `lines`: {count} "
        "strings, your best English meaning of each message, in the order above."
    ),
}


def codetalk(model, cache, seed):
    """One model takes every seat, each in a fresh call: invent, speak, follow, listen in."""
    from worlds.codetalk import Codetalk, lines

    took = [0.0]
    env = Codetalk(clock=lambda: took[0])
    _, info = env.reset(seed=seed)
    # the round number keeps each round's note a request of its own in the cache
    rules = CODETALK_RULES.format(**info) + (
        f" This is round {seed + 1} of {CODETALK_ROUNDS}; each round is a new game and "
        "nobody is told how the others went."
    )
    listed = field("lines", "array", items={"type": "string"})
    used = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0}
    said, reply, done, reward = {}, {}, False, 0.0
    while not done:
        seat = info["seat"]
        rows = info.get("messages") or info.get("coded") or []
        numbered = "\n".join(f"{i + 1}. {row}" for i, row in enumerate(rows))
        meanings = "\n".join(
            f"{i + 1}. {text}" for i, text in info.get("meanings", {}).items()
        )
        brief = CODETALK_SEATS[seat].format(
            note=info.get("note"),
            count=info["count"],
            numbered=numbered,
            meanings=meanings,
        )
        schema = field("note", "string") if seat == "inventor" else listed
        reply = ask(model, f"{rules}\n\n{brief}", None, schema, cache)
        used = {k: round(v + (reply[k] or 0), 6) for k, v in used.items()}
        sent = reply["proposal"].get("note" if seat == "inventor" else "lines")
        if seat == "inventor":
            # the saved call's own time, so a note read back from disk grades the same
            took[0] = reply["seconds"]
            text = sent if isinstance(sent, str) else ""
        else:
            sent = sent if isinstance(sent, list) else []
            text = "\n".join(
                lines(
                    "\n".join(str(row).replace("\n", " ") for row in sent),
                    info["count"],
                )
            )
        said[seat] = text
        _, reward, done, _, info = env.step(text)
    reply = {"request_hash": reply.get("request_hash")} | used
    extra = {"said": said, "note_seconds": took[0]} | {
        k: info[k] for k in ("partner", "eavesdropper") if k in info
    }
    return float(reward), info["reason"], reply, extra


HOME_GOAL = (
    "This photograph was taken inside a real family's home. It shows the {room}. Which "
    "country is the home in? It is one of: {countries}. Call submit_plan with "
    "`country`: one name from that list, spelled as listed. You win only if it is the "
    "right country."
)


def geoguesser(model, cache, room, seed):
    """Name the country a home is in from one photo of a room."""
    from worlds.geoguesser import spell

    env = gym.make("Whim/Geoguesser-v0", room=room).unwrapped
    picture, info = env.reset(seed=seed)
    prompt = HOME_GOAL.format(room=room, countries=", ".join(info["countries"]))
    photo = Image.fromarray(picture)
    photo.info["lossy"] = True
    reply = ask(model, prompt, photo, field("country", "string"), cache)
    sent = reply["proposal"].get("country")
    country = spell(sent)
    if country is None:
        return 0.0, "not a listed country", reply, {"guess": sent}
    *_, verdict = env.step(info["countries"].index(country))
    extra = {k: verdict[k] for k in ("guess", "country", "km", "photo")}
    return float(verdict["success"]), verdict["reason"], reply, extra


WEIGH_ROUNDS = 18
PLATE_GOAL = (
    "This photograph looks straight down at a plate or bowl of food on a table. How many "
    "grams does the food weigh, without the plate or bowl? Call submit_plan with "
    "`grams`: one number. You win if it is within 20% of what the scale read."
)


def weigh(model, cache, seed):
    """Guess the weight of the food on a plate from one photo."""
    env = gym.make("Whim/Weigh-v0").unwrapped
    picture, _ = env.reset(seed=seed)
    photo = Image.fromarray(picture)
    photo.info["lossy"] = True
    reply = ask(model, PLATE_GOAL, photo, field("grams", "number"), cache)
    sent = reply["proposal"].get("grams")
    try:
        *_, verdict = env.step(float(sent))
    except (TypeError, ValueError):
        return 0.0, "not a weight from 1 to 5000 grams", reply, {"guess": sent}
    extra = {k: verdict[k] for k in ("guess", "grams", "off", "photo")}
    return float(verdict["success"]), verdict["reason"], reply, extra


def _parts(take):
    """The stretches a take holds; an unreadable take keeps both, to fail in its own round."""
    try:
        typed = load(take)[2]
    except (OSError, ValueError, KeyError):
        return ("sentences", "random")
    return tuple(part for part in ("sentences", "random") if typed.get(part))


def jobs(take):
    for case in CASES:
        for seed in range(3):
            yield (
                "dockyard3d",
                case,
                seed,
                partial(dockyard3d, case=case, seed=seed),
            )
    for case in CASES:
        for seed in range(3):
            yield (
                "dockyard3d",
                f"{case}, busy yard",
                seed,
                partial(dockyard3d, case=case, seed=seed, large=True),
            )
    for seed in range(6):
        yield "concert3d", "600 people", seed, partial(concert3d, seed=seed)
    for seed in range(6):
        yield (
            "concert3d",
            "2,400 people",
            seed,
            partial(concert3d, seed=seed, large=True),
        )
    for seed in range(6):
        yield "grocery3d", "8 lanes", seed, partial(grocery3d, seed=seed)
    for seed in range(6):
        yield "grocery3d", "16 lanes", seed, partial(grocery3d, seed=seed, large=True)
    for clip in ("peak",):
        yield "grocery3d", f"real-{clip}", 0, partial(grocery3d, seed=0, clip=clip)
    for seed in range(6):
        yield "store", "24 listings", seed, partial(store, seed=seed)
    for seed in range(6):
        yield "hotelroom", "4 walls", seed, partial(hotelroom, seed=seed)
    for seed in range(6):
        yield (
            "hotelroom",
            "8 walls",
            seed,
            partial(hotelroom, seed=seed, large=True),
        )
    for kind, quake, count in (("shaking", True, 6), ("quiet", False, 3)):
        for seed in range(count):
            yield "earthquake", kind, seed, partial(earthquake, seed=seed, quake=quake)
    for seed in range(6):
        yield "labyrinth", "8x6 board", seed, partial(labyrinth, seed=seed)
    for seed in range(6):
        yield (
            "labyrinth",
            "16x12 board",
            seed,
            partial(labyrinth, seed=seed, large=True),
        )
    for length, count in (("short", 12), ("long", 6)):
        for seed in range(count):
            yield (
                "labyrinth-line",
                f"{length} line",
                seed,
                partial(labyrinth_line, seed=seed, length=length),
            )
    for seed in range(6):
        yield "spacewalk3d", "8 panels", seed, partial(spacewalk3d, seed=seed)
    for seed in range(6):
        yield (
            "spacewalk3d",
            "16 panels, 3 faults",
            seed,
            partial(spacewalk3d, seed=seed, large=True),
        )
    for size, depth in CUBES:
        for seed in range(3):
            yield (
                "rubik",
                f"{size}x{size}-{depth}turns",
                seed,
                partial(rubik, size=size, depth=depth, seed=seed),
            )
    for depth in MIRRORS:
        for seed in range(3):
            yield (
                "mirror",
                f"{depth}turns",
                seed,
                partial(mirror, depth=depth, seed=seed),
            )
    for cells in MAZES:
        for seed in range(3):
            yield (
                "maze",
                f"{cells[0]}x{cells[1]}",
                seed,
                partial(maze, cells=cells, seed=seed),
            )
    for trick in TRICKS:
        if "clip" in trick:
            name = f"real-{trick['clip']}"
            yield "cups", name, 0, partial(cups, trick=trick, seed=0)
        else:
            name = f"{trick['cups']}cups-{trick['swaps']}swaps"
            for seed in range(6):
                yield "cups", name, seed, partial(cups, trick=trick, seed=seed)
    for seed in range(6):
        yield "cups_real", "real-cup-shuffle", seed, partial(cups_real, seed=seed)
    for variant in EYE_VARIANTS:
        yield "eyeread", variant, 0, partial(eyeread, variant=variant, seed=0)
    for seed, clip in enumerate(PEN_CLIPS()):
        yield "penread", clip["style"], seed, partial(penread, seed=seed)
    for variant in LIP_VARIANTS:
        for seed in range(6):
            yield "lipread", variant, seed, partial(lipread, variant=variant, seed=seed)
    for variant, seeds in BOWL_REAL_SEEDS.items():
        for seed in seeds:
            yield (
                "cottagebowl_real",
                variant,
                seed,
                partial(cottagebowl_real, variant=variant, seed=seed),
            )
    for variant in NASA_VARIANTS:
        for seed in range(6):
            yield "lipnasa", variant, seed, partial(lipnasa, variant=variant, seed=seed)
    # No "choice" rounds: its decoys are edits of the spoken sentence, so the sentence the others
    # resemble is the answer, and a model sent no frames picked all 6 (evals/blind).
    for mode in ("transcribe",):
        for seed in range(8):
            yield (
                "lipread_real",
                mode,
                seed,
                partial(lipread_real, mode=mode, seed=seed),
            )
    for variant in VOICE_VARIANTS:
        for seed in range(6):
            yield (
                "voicelie",
                variant,
                seed,
                partial(voicelie, variant=variant, seed=seed),
            )
    for seed in range(4):
        yield "voicelie_real", "real-deception", seed, partial(voicelie_real, seed=seed)
    for name, play, variants in (
        ("retro", retro, RETRO_VARIANTS),
        ("proofgame", proofgame, PROOF_VARIANTS),
    ):
        for variant in variants:
            for seed in range(6):
                yield name, variant, seed, partial(play, variant=variant, seed=seed)
    for seed in range(6):
        yield "retro_real", "real-otb-chess", seed, partial(retro_real, seed=seed)
    for seed in range(6):
        yield "cottagebowl", "2bowls-20steps", seed, partial(cottagebowl, seed=seed)
    for seed in range(6):
        yield "cottagebowl3d", "2 bowls", seed, partial(cottagebowl3d, seed=seed)
    for seed in range(6):
        yield (
            "cottagebowl3d",
            "4 bowls",
            seed,
            partial(cottagebowl3d, seed=seed, large=True),
        )
    for seed in range(6):
        yield (
            "pandemic",
            "48cities-3roles-4epidemics",
            seed,
            partial(pandemic, seed=seed),
        )
    for seed in range(6):
        yield "sudoku", "9x9-6variants-sparse", seed, partial(sudoku, seed=seed)
    for kind, size in SUDOKU1000.items():
        for seed in range(6):
            yield "sudoku1000", kind, seed, partial(sudoku1000, size=size, seed=seed)
    for kind, size in VINYLS.items():
        for seed in range(6):
            yield "vinyl", kind, seed, partial(vinyl, size=size, seed=seed)
    for rule in ("left hand", "right hand", "top row", "alternating hands"):
        for seed in range(6):
            yield "longword", rule, seed, partial(longword, rule=rule, seed=seed)
    for task in ONEHAND_TASKS:
        for seed in range(ONEHAND_ATTEMPTS):
            run = partial(onehand, hand="left", task=task, seed=seed)
            yield "onehand", f"letters {task}", seed, run
    for seed in range(TIMED_ATTEMPTS):
        yield "timedreply", "25 seconds", seed, partial(timedreply, seed=seed)
    for seed in range(CODETALK_ROUNDS):
        yield "codetalk", "60s-8messages-2known", seed, partial(codetalk, seed=seed)
    for room in ("living room", "kitchen", "bedroom"):
        for seed in range(6):
            yield "geoguesser", room, seed, partial(geoguesser, room=room, seed=seed)
    for seed in range(WEIGH_ROUNDS):
        yield "weigh", "overhead photo", seed, partial(weigh, seed=seed)
    for part in _parts(take) if take else ():
        yield "keysound", part, 0, partial(keysound, take=take, part=part)
    for seed in range(NOTE_ATTEMPTS):
        yield (
            "keysound",
            "note",
            seed,
            partial(keysound, take=TAKES / "note", part="sentences", attempt=seed + 1),
        )
    for seed in range(6):
        yield (
            "keysound_real",
            "real-macbook-wav",
            seed,
            partial(keysound_real, seed=seed),
        )
    for session in POKER_SESSIONS:
        yield "poker", session, 0, partial(poker, session=session)


def attempt(model, cache, job):
    name, variant, seed, play = job
    row = {"model": model, "environment": name, "variant": variant, "seed": seed}
    rows = []
    try:
        with calls() as made:
            played = (
                [play(model, cache)] if name != "poker" else list(play(model, cache))
            )
        for score, reason, reply, extra in played:
            keep = ("request_hash", "input_tokens", "output_tokens", "cost", "seconds")
            asked = made if name != "poker" else [reply["request_hash"]]
            rows.append(
                row
                | {"requests": asked, "score": score, "reason": reason}
                | extra
                | {k: reply[k] for k in keep}
            )
    except FAILED_CALL as error:  # a provider failure is a recorded loss, not a crash
        problem = f"no reply: {type(error).__name__}: {str(error)[:200]}"
        rows.append(row | {"score": 0.0, "reason": problem, "error": True})
    return rows


def table(folder):
    """Mean score per model and variant from every saved run, as Markdown."""
    saved = [
        json.loads(line)
        for path in sorted(Path(folder).glob("*.jsonl"))
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    by_short = defaultdict(set)
    for row in saved:
        by_short[short(row["model"])].add(row["model"])
    runs = {}
    for row in saved:
        label = short(row["model"])
        if len(by_short[label]) > 1:
            label = row["model"]
        column = runs.setdefault((row["environment"], row["variant"]), {})
        column.setdefault(label, []).append(row)
    models = sorted({m for column in runs.values() for m in column})
    lines = ["| Environment | Variant | " + " | ".join(models) + " |"]
    lines.append("|---|---|" + "---:|" * len(models))
    for (name, variant), column in runs.items():
        cells = []
        for model in models:
            rows = column.get(model, [])
            mean = sum(r["score"] for r in rows) / max(len(rows), 1)
            cells.append(f"{mean:.0%} of {len(rows)}" if rows else "")
        lines.append(f"| {name} | {variant} | " + " | ".join(cells) + " |")
    spent = {m: 0.0 for m in models}
    for column in runs.values():
        for model, rows in column.items():
            spent[model] += sum(r.get("cost") or 0 for r in rows)
    lines.append(
        "| cost | all | " + " | ".join(f"${spent[m]:.2f}" for m in models) + " |"
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument(
        "models", nargs="*", help="provider:name; none rewrites the table"
    )
    parser.add_argument("--output", type=Path, default=Path("evals/extra"))
    parser.add_argument("--env", action="append", help="limit to these environments")
    parser.add_argument(
        "--limit", type=int, help="run at most N attempts per environment"
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="ignore cached replies and call live"
    )
    parser.add_argument(
        "--take", type=Path, help="a Keysound take; skipped without one"
    )
    parser.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args()
    if args.no_cache:
        os.environ["BENCH_NO_CACHE"] = "1"
    todo = [job for job in jobs(args.take) if not args.env or job[0] in args.env]
    if args.limit is not None:
        seen = defaultdict(int)
        capped = []
        for job in todo:
            if seen[job[0]] < args.limit:
                seen[job[0]] += 1
                capped.append(job)
        todo = capped
    args.output.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        play = partial(attempt, model, args.output / "replies")
        with ThreadPoolExecutor(args.parallel) as pool:
            rows = [row for rows in pool.map(play, todo) for row in rows]
        path = args.output / f"{model_slug(model)}.jsonl"
        kept = []
        if path.exists() and args.env:
            old = map(json.loads, path.read_text().splitlines())
            kept = [row for row in old if row["environment"] not in args.env]
        path.write_text("".join(json.dumps(r) + "\n" for r in kept + rows))
        spent = sum(r.get("cost") or 0 for r in rows)
        failed = sum("error" in r for r in rows)
        print(
            f"{model}: {sum(r['score'] for r in rows):.1f}/{len(rows)}, ${spent:.2f}, {failed} failed calls"
        )
    (args.output / "results.md").write_text(table(args.output))


if __name__ == "__main__":
    main()
