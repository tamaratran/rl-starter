"""Grocery as an agent task: a shell in a VM, and six shop floors to walk outside it.

    python -m worlds.agent run worlds.grocery3d.agent gpt-6.3-astra

One attempt is the six shops the benchmark plays (`worlds/bench/extra.py`, seeds 0 to 5). Besides
`shell` and `look` (`worlds/agent`), the agent has `see(shop)`, the view from where it stands,
and `step(shop, move)`, one sidestep or the join. Both return the picture and save it in the VM.
The shops are drawn outside the VM, so the queues' waits never enter it, and joining returns no
verdict. Each shop keeps its {LIMIT} moves and cannot be started again.

The answer is `lanes.json`: `{{"shops": [["left", "join"], ...]}}`, the moves made in each shop in
order. `grade` replays them with `replay`, the environment's own rule, and scores the share of
shops where the fastest lane was joined.
"""

import json
from typing import Annotated, Literal

from PIL import Image
from pydantic import Field

from worlds.agent import HOME, LIMITS

from . import LIMIT, LOADS, MOVES, Grocery3D, replay

__doc__ = __doc__.format(LIMIT=LIMIT)
NAME = "grocery-agent"
ANSWER = "lanes.json"
SEEDS = range(6)  # shop n is seed n - 1
SHOPS = len(SEEDS)
BASKET, HALF, FULL = (
    LOADS[load] for load in ("basket", "half trolley", "full trolley")
)

PROMPT = f"""You are shopping in {SHOPS} supermarkets, one after another, working in a Linux VM.

In each shop you stand behind a row of eight checkout lanes. Each lane has a hanging sign with \
its number and who it serves, and a queue of shoppers. A cashier takes about {BASKET} seconds \
for a shopper carrying a basket, {HALF} for a part-filled trolley and {FULL} for a piled-up \
trolley. The self-checkout lane has one queue for four machines, so it moves four times as fast. \
In each shop, join the lane that will serve you soonest among those that will serve you. What \
you are buying and how you pay changes from shop to shop.

Tools:
- shell(command): run a command in the VM. Python (numpy, Pillow, OpenCV, scipy) is installed; \
the VM has no internet.
- look(path): see a picture file from the VM.
- see(shop): what you see right now in shop 1 to {SHOPS}, and what you are buying there. It \
costs no move.
- step(shop, move): make one move in that shop: left (step one lane left), right (step one lane \
right) or join (join the lane straight ahead of you, which ends that shop). It returns what you \
see afterwards.
Both save their picture in the VM so your code can read it.

Limits: each shop allows {LIMIT} moves; on the {LIMIT}th you join whichever lane you are at. \
Moves cannot be undone, a shop cannot be started again, and you are never told whether the lane \
you joined was the fastest. The shops are independent and can be visited in any order.

Answer: write {HOME}/{ANSWER} holding {{"shops": [[move, ...], ...]}} with exactly {SHOPS} \
lists, list n being every move you made in shop n with step, in order, as the words left, right \
and join. Only that file is graded: each shop is replayed from its list, and you score the share \
of shops where you joined the fastest lane that serves you. A shop whose list is not valid or \
never joins a lane counts as lost; a missing or malformed file scores 0. {LIMITS} Finish by \
writing the file and replying with one line."""


def grade(text):
    try:
        shops = json.loads(text)["shops"]
        if not isinstance(shops, list) or len(shops) != SHOPS:
            raise ValueError(f"{ANSWER} needs {SHOPS} lists of moves")
    except (ValueError, KeyError, TypeError) as problem:
        return {"score": 0.0, "reason": f"invalid answer: {problem}"}
    reasons = []
    for seed, moves in zip(SEEDS, shops):
        if not isinstance(moves, list) or any(m not in MOVES for m in moves):
            reasons.append("invalid moves")
            continue
        try:
            reasons.append(replay(seed, moves)[1]["reason"])
        except RuntimeError:  # moves after the shop ended
            reasons.append("invalid moves")
    reasons = ["joined no lane" if r == "choosing" else r for r in reasons]
    wins = reasons.count("fastest lane")
    return {
        "score": wins / SHOPS,
        "reason": f"{wins} of {SHOPS} fastest lanes",
        "shops": reasons,
    }


def files():
    return {}


def tools(server, kit):
    from mcp.types import TextContent

    Shop = Annotated[int, Field(ge=1, le=SHOPS)]
    open_shops = {}

    def enter(shop):
        if shop not in open_shops:
            env = Grocery3D()
            env.reset(seed=SEEDS[shop - 1])
            open_shops[shop] = env
        return open_shops[shop]

    def shown(tool, given, env):
        info = env.info()
        image = Image.fromarray(env.render())
        where = f"{HOME}/views/shop{given['shop']}_{env.moves:02d}.png"
        kit.put(where, image)
        if info["reason"] == "choosing":
            state = f"{info['moves_left']} moves left."
        else:
            state = "You have joined the lane ahead of you. This shop is over."
        text = f"Shop {given['shop']}: you have {info['shopper']}. {state} Saved in the VM at {where}"
        kit.note(tool, given, text, image)
        return [kit.shown(image), TextContent(type="text", text=text)]

    @server.tool(structured_output=False)
    def see(shop: Shop):
        """What you see right now in one shop, and what you are buying there."""
        kit.spend()
        return shown("see", {"shop": shop}, enter(shop))

    @server.tool(structured_output=False)
    def step(shop: Shop, move: Literal[MOVES]):
        """Make one move in one shop: left, right or join. Returns what you see afterwards."""
        kit.spend()
        env = enter(shop)
        if env.reason != "choosing":
            raise ValueError(f"Shop {shop} is over: you have already joined a lane")
        env.step(MOVES.index(move))
        return shown("step", {"shop": shop, "move": move}, env)
