"""Collect the complete worker decision tree for each practice or test start."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .practice import TRAIN_SEEDS
from .protocol import WORKERS
from .tasks import case_id, cases, task_for
from .worker import ask

TEST_SEEDS = (970101, 970102, 970103)
SPLITS = {"practice": TRAIN_SEEDS, "test": TEST_SEEDS}


def collect(job, seeds, cache):
    name, options, worker = job
    task = task_for(name, options)
    case = case_id(name, options)
    rows = []
    for seed in seeds:
        image, prompt = task.scene(case, seed)
        first = ask(worker, prompt, image, task.SCHEMA, cache)
        trace, history = task.execute(case, seed, first["proposal"])
        second = None
        if not trace["verdict"]["score"]:
            request = task.revision(prompt, first["proposal"], trace, history)
            second = ask(worker, request, image, task.SCHEMA, cache)
        rows.append(
            {
                "environment": name,
                "options": options,
                "seed": seed,
                "worker": worker,
                "first": first,
                "revision": second,
            }
        )
        print(name, options, seed, worker, trace["verdict"]["reason"], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parallel", type=int, default=8)
    args = parser.parse_args()
    jobs = [(name, options, worker) for name, options in cases() for worker in WORKERS]
    with ThreadPoolExecutor(args.parallel) as pool:
        rows = [
            r
            for group in pool.map(
                lambda job: collect(job, SPLITS[args.split], args.cache), jobs
            )
            for r in group
        ]
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
