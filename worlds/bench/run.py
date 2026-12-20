"""Run models on every task variant and save graded attempts with their cost."""

import argparse
import json
import os
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import gymnasium as gym
import requests
from PIL import Image

import worlds  # noqa: F401
from worlds.backwards import MODES
from worlds.backwards.tasks import EXERCISES
from worlds.orchestration.tasks import case_id, cases, task_for

from .models import ask
from .site import model_slug

SEEDS = (970101, 970102, 970103)
PROGRAM = {
    "type": "object",
    "properties": {"program": {"type": "string"}},
    "required": ["program"],
    "additionalProperties": False,
}

FAILED_CALL = (
    requests.RequestException,
    RuntimeError,
    KeyError,
    OSError,
    subprocess.SubprocessError,
)


def jobs():
    for name, options in cases():
        for seed in SEEDS:
            yield name, options, seed
    for exercise in EXERCISES:
        for mode in MODES:
            yield "backwards", {"task": exercise, "mode": mode}, SEEDS[0]


def label(name, options):
    if name == "backwards":
        return options["mode"]
    return "-".join(str(v) for v in options.values()) or "default"


def attempt(model, job, cache):
    name, options, seed = job
    row = {"model": model, "environment": name, "variant": label(name, options)}
    row |= {"options": options, "seed": seed}
    try:
        if name == "backwards":
            env = gym.make("Whim/Backwards-v0").unwrapped
            image, info = env.reset(seed=seed, options=options)
            prompt = (
                info["statement"]
                + " Call submit_plan with your submission in `program`."
            )
            reply = ask(model, prompt, Image.fromarray(image), PROGRAM, cache)
            program = reply["proposal"].get("program")
            *_, verdict = env.step(program[:4000] if isinstance(program, str) else "")
            row |= {"score": float(verdict["success"]), "reason": verdict["reason"]}
        else:
            task = task_for(name, options)
            case = case_id(name, options)
            image, prompt = task.scene(case, seed)
            reply = ask(model, prompt, image, task.SCHEMA, cache)
            trace, _ = task.execute(case, seed, reply["proposal"])
            verdict = trace["verdict"]
            row |= {"score": float(verdict["score"]), "reason": verdict["reason"]}
            row["actions"] = trace["actions"]
    except FAILED_CALL as error:  # a provider failure is a recorded loss, not a crash
        return row | {
            "score": 0.0,
            "reason": f"no reply: {type(error).__name__}",
            "error": True,
        }
    keep = ("request_hash", "input_tokens", "output_tokens", "cost", "seconds")
    return row | {k: reply[k] for k in keep}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models", nargs="+", help="provider:name, see worlds/bench/models.py"
    )
    parser.add_argument("--output", type=Path, default=Path("evals/bench"))
    parser.add_argument("--env", action="append", help="limit to these environments")
    parser.add_argument(
        "--limit", type=int, help="run at most N attempts per environment"
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="ignore cached replies and call live"
    )
    parser.add_argument("--parallel", type=int, default=6)
    args = parser.parse_args()
    if args.no_cache:
        os.environ["BENCH_NO_CACHE"] = "1"
    todo = [job for job in jobs() if not args.env or job[0] in args.env]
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
        with ThreadPoolExecutor(args.parallel) as pool:
            rows = list(
                pool.map(partial(attempt, model, cache=args.output / "replies"), todo)
            )
        path = args.output / f"{model_slug(model)}.jsonl"
        kept = []
        if path.exists() and args.env:
            old = map(json.loads, path.read_text().splitlines())
            kept = [row for row in old if row["environment"] not in args.env]
        path.write_text("".join(json.dumps(r) + "\n" for r in kept + rows))
        wins, failed = sum(r["score"] for r in rows), sum("error" in r for r in rows)
        spent = sum(r.get("cost") or 0 for r in rows)
        print(
            f"{model}: {wins:.0f}/{len(rows)} wins, ${spent:.2f}, {failed} failed calls"
        )


if __name__ == "__main__":
    main()
