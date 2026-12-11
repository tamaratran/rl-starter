"""Collect both worker branches on six practice starts, including revisions after failed tests."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .dockyard import SCHEMA, execute, revision, scene
from .worker import MODELS, ask

CASES = ("straight", "angle", "pullup")
TRAIN_SEEDS = (14001, 14002)
TEST_SEEDS = (970001, 970002, 970003)


def collect(job, cache_dir):
    case, seed, worker = job
    image, prompt = scene(case, seed)
    first = ask(worker, prompt, image, SCHEMA, cache_dir)
    trace, history = execute(case, seed, first["proposal"])
    second = None
    if not trace["verdict"]["score"]:
        request = revision(prompt, first["proposal"], trace, history)
        second = ask(worker, request, image, SCHEMA, cache_dir)
    result = {
        "case": case,
        "seed": seed,
        "worker": worker,
        "first": first,
        "revision": second,
    }
    print(case, seed, worker, trace["verdict"]["reason"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jobs = [
        (case, seed, worker)
        for case in CASES
        for seed in TRAIN_SEEDS
        for worker in MODELS
    ]
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda job: collect(job, args.cache), jobs))
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
