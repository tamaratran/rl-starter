"""The cast of checkout queues, each paired with its offline Blender render."""

import json
from functools import lru_cache
from pathlib import Path

LOADS = {"basket": 45, "half trolley": 100, "full trolley": 200}
TILLS = 4
DELAYS = {"coins": 90, "coupons": 60, "child": 40, "phone": 30}
RULES = (
    "Count only the foreground queue. Each adult takes 45 seconds for a red basket, "
    "100 for a part-filled trolley or 200 for a full trolley topped with toilet rolls. "
    "A coin jar counts as a basket plus 90 seconds. An older shopper with a walking stick multiplies the "
    "load time by 1.5. Add 40 seconds for a child, 30 for a phone and 60 for a strip "
    "of coupons. A child is not another customer. Multiply the total by 1.5 for a trainee "
    "or 0.75 for a bagger. A sleeping cashier (blue Zs at this till) adds 120 seconds once. "
    "Each self-checkout lane has four machines sharing one queue, so divide its total by four."
)


def wait(kind, queue, *, trainee=False, bagger=False, asleep=False):
    """Seconds until service. Old saved customers only have a load and appearance."""
    total = 0
    for person in queue:
        total += LOADS[person["load"]] * (1.5 if person.get("elder") else 1)
        total += sum(delay for cue, delay in DELAYS.items() if person.get(cue))
    if kind == "self":
        return total / TILLS
    rate = 1.5 if trainee else 0.75 if bagger else 1.0
    return total * rate + (120 if asleep else 0)


def lane_wait(lane):
    return wait(
        lane["kind"],
        lane["queue"],
        trainee=lane.get("trainee"),
        bagger=lane.get("bagger"),
        asleep=lane.get("asleep"),
    )


@lru_cache(maxsize=1)
def cast():
    batches = json.loads(Path(__file__).with_name("queues.json").read_text())
    result = {}
    for batch, shop in enumerate(batches):
        for i in shop.get("views", range(len(shop["lanes"]))):
            key = f"{batch:02d}-{i}"
            result[key] = dict(shop["lanes"][i], view=key)
            del result[key]["sign"]  # runtime signs depend on the lane assignment
    return result


@lru_cache(maxsize=12)
def candidates(kind, busy):
    """Reserve basket-only queues for express. Card-only customers never bring coins."""
    fixture = kind if kind in ("closed", "self") else "cashier"
    keys = []
    for key, lane in cast().items():
        if lane["kind"] != fixture:
            continue
        # In busy shops omit the shortest staffed queues, otherwise the same
        # quick pair with a bagger dominates the larger shops.
        if busy and fixture == "cashier" and lane_wait(lane) < 90:
            continue
        if kind == "express" and any(p["load"] != "basket" for p in lane["queue"]):
            continue
        if kind == "card" and any(p.get("coins") for p in lane["queue"]):
            continue
        keys.append(key)
    return keys


def arrange(rng, kinds, showcase=False, busy=False):
    """Assign restricted lanes first so the unrestricted ones cannot exhaust them."""
    lanes = [None] * len(kinds)
    used = set()
    if showcase:
        source = kinds.index("cashier")
        kinds[4], kinds[source] = kinds[source], kinds[4]
        lanes[4] = cast()["08-4"]
        used.add("08-4")
    priority = ("express", "card", "self", "closed", "cash", "cashier")
    for i in sorted(range(len(kinds)), key=lambda i: priority.index(kinds[i])):
        if lanes[i] is not None:
            continue
        kind = kinds[i]
        keys = candidates(kind, busy)
        unused = [key for key in keys if key not in used]
        key = str(rng.choice(unused or keys))
        used.add(key)
        lanes[i] = dict(cast()[key], kind=kind)
    return lanes
