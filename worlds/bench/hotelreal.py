"""Run the real-video Hotel Room page: frames of a guest's room tour, take or leave per thing.

    python -m worlds.bench.hotelreal FRAMES "command:python -m worlds.bench.codex gpt-6.3-astra"

FRAMES holds one folder of numbered JPEGs per room (`motel`, `pink`, `newyork`): 2 frames per
second of each clip with the caption strip blurred. The footage is not in this repository. The
labels are what the guest does with each thing in the clip. Every thing must be right to win.
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from worlds.bench.models import ask
from worlds.bench.site import model_slug

OUT = Path("evals/hotelreal")
RUNS = 2
ROOMS = {
    "motel": {
        "Keurig coffee machine": "leave",
        "K-Cup coffee pods": "take",
        "paper cups": "take",
        "napkins": "take",
        "salt and pepper shakers": "leave",
        "ceramic tissue box cover": "leave",
        "cardboard box of tissues": "take",
        "paper towel holder": "leave",
        "roll of paper towels": "take",
        "ice bucket": "leave",
    },
    "pink": {
        "bathrobes": "leave",
        "hairdryer": "leave",
        "towels": "leave",
        "slippers": "take",
        "wall-mounted soap dispensers": "leave",
        "television": "leave",
        "TV remote": "leave",
        "lamp": "leave",
        "toilet paper holder": "leave",
        "rolls of toilet paper": "take",
    },
    "newyork": {
        "shampoo": "take",
        "conditioner": "take",
        "body wash": "take",
        "lotion": "take",
        "bar of soap": "take",
        "shower cap": "take",
        "coffee bags": "take",
        "tea bags": "take",
        "paper cups": "take",
        "coffee creamers": "take",
        "sugar packets": "take",
        "rolls of toilet paper": "take",
        "box of tissues": "take",
        "notepad and pen": "take",
        "drinks in the minibar fridge": "leave",
        "Pringles": "leave",
    },
}


def key(name):
    return re.sub(r"\W+", "_", name.lower()).strip("_")


def attempt(frames, model, room, run):
    things = ROOMS[room]
    paths = sorted(
        (frames / room).glob("*.jpg"), key=lambda p: int(re.sub(r"\D", "", p.stem))
    )
    if not paths:
        raise SystemExit(f"no frames for {room} in {frames}")
    pictures = [Image.open(path).convert("RGB") for path in paths]
    fields = {key(n): {"type": "string", "enum": ["take", "leave"]} for n in things}
    schema = {"type": "object", "properties": fields, "required": sorted(fields)}
    schema["additionalProperties"] = False
    prompt = (
        f"These {len(pictures)} pictures are frames, in order, 2 per second, from a muted "
        "video filmed by a hotel guest who walks round the room showing which of the hotel's "
        "things a guest takes home and which stay in the room. The on-screen captions are "
        "blurred out. Watch what the guest does with each thing. For each of these things, "
        "say whether the guest takes it or leaves it: " + "; ".join(sorted(things)) + ". "
        f"Call submit_plan with `take` or `leave` for every one. (run {run})"
    )
    row = {"model": model, "environment": "hotelreal", "variant": room, "seed": run}
    try:
        reply = ask(model, prompt, pictures, schema, str(OUT / "replies"))
    except Exception as error:  # a failed call is a recorded loss
        return row | {"score": 0.0, "reason": f"no reply: {str(error)[:200]}", "error": True}
    sent = reply["proposal"] or {}
    wrong = [n for n, v in things.items() if sent.get(key(n)) != v]
    return row | {
        "score": float(not wrong),
        "reason": "every thing right" if not wrong else "wrong: " + ", ".join(wrong),
        "answer": {n: sent.get(key(n)) for n in things},
        "request_hash": reply["request_hash"],
    }


def main():
    frames = Path(sys.argv[1])
    for model in sys.argv[2:]:
        jobs = [(room, run) for room in ROOMS for run in range(RUNS)]
        with ThreadPoolExecutor(3) as pool:
            rows = list(pool.map(lambda job: attempt(frames, model, *job), jobs))
        path = OUT / f"{model_slug(model)}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(model, sum(r["score"] for r in rows), "of", len(rows))


if __name__ == "__main__":
    main()
