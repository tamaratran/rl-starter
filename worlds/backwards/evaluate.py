"""Ask each frozen worker for every exercise forwards and backwards, then grade in the environment."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gymnasium as gym
from PIL import Image

import worlds  # noqa: F401
from worlds.orchestration.worker import MODELS, ask

from . import LIMIT, MODES
from .tasks import EXERCISES

SCHEMA = {
    "type": "object",
    "properties": {"program": {"type": "string"}},
    "required": ["program"],
    "additionalProperties": False,
}
SEED = 2026


def attempt(job, cache=None, recorded=None):
    worker, task, mode = job
    env = gym.make("Whim/Backwards-v0").unwrapped
    image, info = env.reset(seed=SEED, options={"task": task, "mode": mode})
    prompt = info["statement"] + " Call submit_plan with your submission in `program`."
    reply = ask(
        worker, prompt, Image.fromarray(image), SCHEMA, cache, recorded=recorded
    )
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
        "--recorded", action="store_true", help="grade saved replies, no API calls"
    )
    parser.add_argument(
        "--workers", nargs="+", choices=list(MODELS), default=list(MODELS)
    )
    args = parser.parse_args()
    replies = args.out / "replies"
    recorded = None
    if args.recorded:
        recorded = {p.stem: json.loads(p.read_text()) for p in replies.glob("*.json")}
    jobs = [(w, t, m) for w in args.workers for t in EXERCISES for m in MODES]
    with ThreadPoolExecutor(6) as pool:
        runs = list(pool.map(lambda job: attempt(job, replies, recorded), jobs))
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
