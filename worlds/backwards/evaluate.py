"""Ask each worker for every exercise forwards and backwards, then grade in the environment.

The workers answer through Claude Code and Codex signed in to a subscription, with every tool off.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gymnasium as gym
from PIL import Image

import worlds  # noqa: F401
from worlds.bench.models import ask, request

from . import LIMIT, MODES
from .tasks import EXERCISES

SCHEMA = {
    "type": "object",
    "properties": {"program": {"type": "string"}},
    "required": ["program"],
    "additionalProperties": False,
}
SEED = 2026
MODELS = {"fable": "claude-code:claude-fable-5-2", "astra": "codex:gpt-6.3-astra"}


def listed(runs):
    """The request each saved attempt was answered under, read from `runs.jsonl`."""
    rows = [json.loads(line) for line in Path(runs).read_text().splitlines()]
    return {(r["worker"], r["task"], r["mode"]): r["request_hash"] for r in rows}


def attempt(job, cache=None, recorded=None, saved=None):
    worker, task, mode = job
    env = gym.make("Whim/Backwards-v0").unwrapped
    image, info = env.reset(seed=SEED, options={"task": task, "mode": mode})
    prompt = info["statement"] + " Call submit_plan with your submission in `program`."
    picture = Image.fromarray(image)
    if recorded is None:
        reply = ask(MODELS[worker], prompt, picture, SCHEMA, cache)
    else:
        key = request(MODELS[worker], prompt, picture, SCHEMA)[1]
        # The key covers the PNG bytes, which differ between machines: fall back to the
        # request the saved runs list for this attempt.
        if key not in recorded and saved:
            key = saved.get(job, key)
        if key not in recorded:
            raise ValueError(f"No recorded reply for request {key}")
        reply = recorded[key]
    program = reply["proposal"].get("program")
    # An overlong or missing program is graded as an empty submission and saved as such.
    program = program if isinstance(program, str) and len(program) <= LIMIT else ""
    *_, verdict = env.step(program)
    return {
        "worker": worker,
        "task": task,
        "mode": mode,
        "request_hash": reply["request_hash"],
        "program": program,
        **verdict,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("evals/backwards"))
    parser.add_argument(
        "--recorded", action="store_true", help="grade saved replies, no model calls"
    )
    parser.add_argument("--workers", nargs="+", choices=list(MODELS), default=["fable"])
    args = parser.parse_args()
    replies = args.out / "replies"
    recorded = saved = None
    if args.recorded:
        recorded = {p.stem: json.loads(p.read_text()) for p in replies.glob("*.json")}
        runs = args.out / "runs.jsonl"
        saved = listed(runs) if runs.exists() else None
    jobs = [(w, t, m) for w in args.workers for t in EXERCISES for m in MODES]
    with ThreadPoolExecutor(6) as pool:
        runs = list(pool.map(lambda job: attempt(job, replies, recorded, saved), jobs))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "runs.jsonl").write_text(
        "".join(json.dumps(run) + "\n" for run in runs)
    )
    for worker in args.workers:
        for mode in MODES:
            mine = [r for r in runs if r["worker"] == worker and r["mode"] == mode]
            wins = sum(r["success"] for r in mine)
            misses = ", ".join(
                f"{r['task']} ({r['reason']})" for r in mine if not r["success"]
            )
            print(f"{worker:6} {mode:9} {wins}/{len(mine)}  {misses}")


if __name__ == "__main__":
    main()
