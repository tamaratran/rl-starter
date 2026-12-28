"""Write each saved shift as a replay: every request the model got next to its reply.

python -m worlds.cottagebowl3d.replay out/ evals/cottagebowl3d

Each run becomes `<model>-seed<N>.mp4`, one frame per picture sent (frame k is request k),
and `<model>-seed<N>.json` with the prompt, the reply and what the move did, step by step.
`index.json` lists them. The prompt of step k is `goal` followed by that step's `tail`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from worlds.bench.extra import (
    KITCHEN_GOAL,
    KITCHEN_GOAL_LARGE,
    KITCHEN_SCHEMA,
    KITCHEN_WALK_GOAL,
    kitchen_prompt,
)
from worlds.bench.site import model_slug, short
from worlds.dockyard3d.film import encode

from . import HEIGHT, MOVES, WIDTH, CottageBowl3D
from .scene import VIEWS

FPS = 1


class SavedKitchen(CottageBowl3D):
    """Replay the moves against the rules, reading each original observation from disk."""

    def __init__(self, inputs, requests):
        super().__init__(walkthrough=True)
        self.inputs = inputs
        self.requests = requests

    def render(self):
        if self.moves == len(self.requests):
            return super().render()  # final state after the last request
        key = self.requests[self.moves]
        self.sent = json.loads((self.inputs / f"{key}.json").read_text())
        (picture,) = self.sent["pictures"]
        with Image.open(self.inputs / "pictures" / picture) as image:
            return np.asarray(image.convert("RGB"))


def replay(row, inputs=None):
    """The pictures sent in order, and for each one the prompt, reply and outcome."""
    walkthrough = row.get("walkthrough", False)
    if walkthrough and inputs is not None:
        env = SavedKitchen(inputs, row["requests"])
    else:
        env = CottageBowl3D(walkthrough=walkthrough, **row.get("size", {}))
    frame, info = env.reset(seed=row["seed"])
    wording = KITCHEN_GOAL_LARGE if row.get("size") else KITCHEN_GOAL
    if walkthrough:
        wording = KITCHEN_WALK_GOAL
    goal = wording.format(**info)
    frames, steps, sent = [], [], []
    replies = row.get("replies") or [None] * len(row["actions"])
    if isinstance(env, SavedKitchen) and len(replies) != len(env.requests):
        raise ValueError("Every saved request needs its reply")
    for k, reply in enumerate(replies):
        frames.append(frame)
        prompt = kitchen_prompt(info, sent, wording)
        if isinstance(env, SavedKitchen) and (
            env.sent["prompt"] != prompt or env.sent["schema"] != KITCHEN_SCHEMA
        ):
            raise ValueError(f"Request {k + 1} differs from the saved input")
        step = {
            "tail": prompt.removeprefix(goal),
            "reply": reply,
        }
        steps.append(step)
        if k >= len(row["actions"]):  # the reply that held no move ended the run
            step["outcome"] = "no move sent; the run ended"
            break
        move, x, y = row["actions"][k]
        step["action"] = [move, x, y]
        touched = env.under(x, y) if move == "use" else None
        frame, _, done, _, info = env.step((MOVES.index(move), x, y))
        sent.append([move, x, y])
        outcome = f"facing the {VIEWS[env.view]}"
        if move == "use":
            outcome = f"touched {touched or 'nothing'}; " + outcome
        if not info["within_reach"]:
            outcome += ", out of reach of it"
        step["outcome"] = outcome + (f". Ended: {info['reason']}" if done else "")
    frames.append(frame)  # what the last move left, which no request showed
    if float(info["success"]) != row["score"]:
        raise ValueError(f"seed {row['seed']} replays to {info['reason']!r}")
    return frames, {
        "environment": "cottagebowl3d",
        "model": short(row["model"]).partition(" via ")[0],
        "seed": row["seed"],
        "score": row["score"],
        "reason": row["reason"],
        "ticket": info["brief"],
        "goal": goal,
        "schema": KITCHEN_SCHEMA,
        "steps": steps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument(
        "--model-clips",
        type=Path,
        help="Also write the page's seed 5 clips at six moves per second here.",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    index = []
    for path in sorted(p for folder in args.folders for p in folder.glob("*.jsonl")):
        for row in map(json.loads, path.read_text().splitlines()):
            if row["environment"] != "cottagebowl3d" or "actions" not in row:
                continue
            slug = model_slug(row["model"]).rpartition("-claude_code-")[2]
            slug = slug.removeprefix("command-codex-")
            stem = f"{slug}-seed{row['seed']}"
            stem += "-large" if row.get("size") else ""
            if any(entry["run"] == f"{stem}.json" for entry in index):
                raise ValueError(f"two saved runs would both be written as {stem}")
            frames, run = replay(row, path.parent / "replies/inputs")
            if args.model_clips and row["seed"] == 5 and not row.get("size"):
                encode(
                    (f.tobytes() for f in frames),
                    args.model_clips / f"{slug}.mp4",
                    (WIDTH, HEIGHT),
                    6,
                )
            encode(
                (f.tobytes() for f in frames),
                args.out / f"{stem}.mp4",
                (WIDTH, HEIGHT),
                FPS,
            )
            run |= {"video": f"{stem}.mp4", "fps": FPS, "size": [WIDTH, HEIGHT]}
            (args.out / f"{stem}.json").write_text(json.dumps(run) + "\n")
            keys = ("model", "seed", "score", "reason")
            index.append({k: run[k] for k in keys} | {"run": f"{stem}.json"})
            print(stem, run["score"], len(run["steps"]), "requests")
    (args.out / "index.json").write_text(json.dumps(index, indent=1) + "\n")


if __name__ == "__main__":
    main()
