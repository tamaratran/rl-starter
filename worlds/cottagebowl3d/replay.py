"""Write each saved shift as a replay: every request the model got next to its reply.

python -m worlds.cottagebowl3d.replay out/ evals/claude-code evals/codex evals/antigravity

Each run becomes `<model>-seed<N>.mp4`, one frame per picture sent (frame k is request k),
and `<model>-seed<N>.json` with the prompt, the reply and what the move did, step by step.
`index.json` lists them. The prompt of step k is `goal` followed by that step's `tail`.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from worlds.bench.extra import (
    KITCHEN_GOAL,
    KITCHEN_GOAL_LARGE,
    KITCHEN_SCHEMA,
    kitchen_prompt,
)
from worlds.bench.site import model_slug, short
from worlds.dockyard3d.film import encode

from . import HEIGHT, MOVES, WIDTH, CottageBowl3D
from .scene import VIEWS

FPS = 1


def replay(row):
    """The pictures sent in order, and for each one the prompt, reply and outcome."""
    env = CottageBowl3D(**row.get("size", {}))
    frame, info = env.reset(seed=row["seed"])
    wording = KITCHEN_GOAL_LARGE if row.get("size") else KITCHEN_GOAL
    goal = wording.format(**info)
    frames, steps, sent = [], [], []
    replies = row.get("replies") or [None] * len(row["actions"])
    for k, reply in enumerate(replies):
        frames.append(frame)
        step = {
            "tail": kitchen_prompt(info, sent, wording).removeprefix(goal),
            "reply": reply,
        }
        steps.append(step)
        if k >= len(row["actions"]):  # the reply that held no move ended the run
            step["outcome"] = "no move sent; the run ended"
            break
        move, x, y = row["actions"][k]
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
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    index = []
    for path in sorted(p for folder in args.folders for p in folder.glob("*.jsonl")):
        for row in map(json.loads, path.read_text().splitlines()):
            if row["environment"] != "cottagebowl3d" or "actions" not in row:
                continue
            frames, run = replay(row)
            stem = f"{model_slug(row['model']).rpartition('-claude_code-')[2]}"
            stem = f"{stem.removeprefix('command-codex-')}-seed{row['seed']}"
            stem += "-large" if row.get("size") else ""
            if any(entry["run"] == f"{stem}.json" for entry in index):
                raise ValueError(f"two saved runs would both be written as {stem}")
            encode(
                (np.ascontiguousarray(f).tobytes() for f in frames),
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
