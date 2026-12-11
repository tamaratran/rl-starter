"""Paired held-out evaluation. The controller can call workers, test plans and request revisions."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import torch

from worlds.vlm_policy import ActionTokenPolicy

from .practice import CASES, TEST_SEEDS
from .protocol import TASK, episode
from .worker import ask


def summarize(rows):
    result = {}
    for name in dict.fromkeys(r["strategy"] for r in rows):
        runs = [r for r in rows if r["strategy"] == name]

        def wins(group):
            return sum(r["trace"]["verdict"]["score"] for r in group)

        result[name] = {
            "episodes": len(runs),
            "wins": wins(runs),
            "wins_by_case": {
                c: wins([r for r in runs if r["case"] == c]) for c in CASES
            },
            "worker_calls": sum(r["worker_calls"] for r in runs),
            "first_worker": dict(Counter(r["events"][0]["worker"] for r in runs)),
            "tests": sum(r["tests"] for r in runs),
            "revisions": sum(r["worker_calls"] - 1 for r in runs),
            "empty_submissions": sum(not r["trace"]["actions"] for r in runs),
            "mean_utility": round(sum(r["utility"] for r in runs) / len(runs), 4),
            "reasons": dict(Counter(r["trace"]["verdict"]["reason"] for r in runs)),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    workers = parser.add_mutually_exclusive_group(required=True)
    workers.add_argument(
        "--cache", type=Path, help="Live API calls with a persistent response cache"
    )
    workers.add_argument(
        "--recorded",
        type=Path,
        help="Offline paired run from a previously saved runs.jsonl",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    driver = ActionTokenPolicy(args.model_path, "AB", TASK)
    rows = []
    recorded = None
    if args.recorded:
        recorded = {
            e["reply"]["request_hash"]: e["reply"]
            for line in args.recorded.read_text().splitlines()
            for e in json.loads(line)["events"]
            if "reply" in e
        }

    inference_lock = Lock()

    def choose(image, prompt):
        with inference_lock:
            return driver.act(driver.encode(image, prompt))

    def worker_call(worker, prompt, image, schema):
        return ask(worker, prompt, image, schema, args.cache, recorded=recorded)

    for strategy in (
        "astra",
        "fable",
        "untrained",
        "trained",
        "astra-test",
        "fable-test",
    ):
        if strategy == "trained":
            driver.restore(args.checkpoint)
        starts = [(case, seed) for case in CASES for seed in TEST_SEEDS]

        def run(start, strategy=strategy):
            case, seed = start
            row = episode(case, seed, strategy, choose, worker_call)
            (args.output / f"{strategy}-{case}-{seed}.json").write_text(
                json.dumps(row, indent=2) + "\n"
            )
            return row

        with ThreadPoolExecutor(3) as pool:
            rows.extend(pool.map(run, starts))
        print(strategy, summarize(rows)[strategy], flush=True)
    (args.output / "report.json").write_text(
        json.dumps(summarize(rows), indent=2) + "\n"
    )
    (args.output / "runs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )


if __name__ == "__main__":
    main()
