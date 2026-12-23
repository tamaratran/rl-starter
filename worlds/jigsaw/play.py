"""Let a model put a jigsaw together with a mouse, and save its drags.

python -m worlds.jigsaw.play claude-code:claude-opus-5-5 codex:gpt-6.3-astra --pieces 24 --seeds 0 1 2

Any model `worlds.bench.models` can reach will do. Each turn the model is shown the table as a
picture and answers with a note to itself and up to five drags, which are made in order before it
looks again. It never sees an earlier picture, only its notes and what its last drags did.
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
from PIL import Image

import worlds  # noqa: F401
from worlds.bench.models import PROVIDERS, encode

from . import HARD, HEIGHT, PICTURES, SIZES, WIDTH

RUNS = Path(__file__).resolve().parents[2] / "evals" / "jigsaw"
BATCH = 5  # drags a model may make between looks
RECALL = 6  # turns of its own notes and drags a model is shown again
SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {
            "type": "string",
            "description": "What you want to remember. Earlier pictures are not shown again.",
        },
        "drags": {
            "type": "array",
            "minItems": 1,
            "maxItems": BATCH,
            "items": {
                "type": "object",
                "properties": {
                    "from_x": {"type": "integer"},
                    "from_y": {"type": "integer"},
                    "to_x": {"type": "integer"},
                    "to_y": {"type": "integer"},
                },
                "required": ["from_x", "from_y", "to_x", "to_y"],
            },
        },
    },
    "required": ["notes", "drags"],
}
DID = {
    "missed": "pressed on bare table, nothing moved",
    "moved": "moved, joined nothing",
    "joined": "clicked into place",
}


def prompt(statement, turns, facts, left):
    past = "\n".join(
        f"{n}. notes: {turn['notes']}\n"
        + "\n".join(f"   drag {drag}: {DID[did]}" for drag, did in zip(turn["drags"], turn["events"]))  # fmt: skip
        for n, turn in list(enumerate(turns, 1))[-RECALL:]
    )
    return (
        f"{statement}\n\n"
        f"The picture is the screen now, {WIDTH} pixels wide and {HEIGHT} tall, with (0, 0) at "
        "the top left. A drag presses the mouse at one point, which must be on a piece, and "
        "lets go at another. The piece moves by the distance dragged. The picture on the "
        "puzzle is not shown anywhere else.\n\n"
        f"The largest joined part has {facts['largest']} pieces, and there are "
        f"{facts['parts']} separate parts. You have {left} drags left.\n\n"
        f"Your latest turns:\n{past or 'None yet.'}\n\n"
        f"Answer with your notes and one to {BATCH} drags, made in order before you look again."
    )


def point(value, most):
    try:
        return min(max(int(value), 0), most - 1)
    except (TypeError, ValueError):
        return 0


def episode(model, seed, pieces, picture=None, looks=None):
    """One puzzle: every drag in order, the model's notes, and the verdict."""
    provider, name = model.split(":", 1)
    env = gym.make("Whim/Jigsaw-v0", pieces=pieces, picture=picture).unwrapped
    screen, facts = env.reset(seed=seed)
    statement = facts.pop("statement")
    looks = looks or 2 * pieces
    turns, drags, over = [], [], False
    while not over and len(turns) < looks:
        ask = prompt(statement, turns, facts, env.limit - env.drags)
        for attempt in range(3):  # a harness that fails outright gets two more tries
            try:
                plan = PROVIDERS[provider](
                    name, ask, [encode(Image.fromarray(screen))], SCHEMA, 16384
                )[0]
                break
            except RuntimeError:
                if attempt == 2:
                    raise
        asked = plan.get("drags") if isinstance(plan.get("drags"), list) else []
        turn = {"notes": str(plan.get("notes", ""))[:1200], "drags": [], "events": []}
        for drag in asked[:BATCH]:
            if not isinstance(drag, dict) or over:
                continue
            action = [
                point(drag.get("from_x"), WIDTH), point(drag.get("from_y"), HEIGHT),
                point(drag.get("to_x"), WIDTH), point(drag.get("to_y"), HEIGHT),
            ]  # fmt: skip
            screen, _, done, spent, facts = env.step(action)
            turn["drags"].append(action)
            turn["events"].append(facts["event"])
            drags.append(action)
            over = done or spent
        turns.append(turn)
    return {
        "model": model, "seed": seed, "pieces": pieces, "picture": env.name,
        "looks": len(turns), "verdict": facts, "drags": drags, "turns": turns,
    }  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("models", nargs="+", help="provider:name, as in worlds.bench")
    parser.add_argument("--pieces", type=int, choices=sorted(SIZES), default=24)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--picture", choices=PICTURES + HARD, help="default: drawn by the seed")
    parser.add_argument("--looks", type=int, help="pictures the model may ask for")
    parser.add_argument("--output", type=Path, default=RUNS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        if model.split(":", 1)[0] not in PROVIDERS:
            raise SystemExit(f"Name the model as provider:name from {sorted(PROVIDERS)}")  # fmt: skip
        for seed in args.seeds:
            record = episode(model, seed, args.pieces, args.picture, args.looks)
            name = model.split(":", 1)[1].replace("/", "-")
            kind = f"{args.picture}-" if args.picture else ""
            path = args.output / f"{name}-{kind}{args.pieces}-{seed}.json"
            path.write_text(json.dumps(record, indent=1) + "\n")
            print(model, args.pieces, seed, json.dumps(record["verdict"]))


if __name__ == "__main__":
    main()
