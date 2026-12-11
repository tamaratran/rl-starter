"""Train on the practice split, then evaluate seven policies on matched recorded worker samples."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch

from worlds.vlm_policy import ActionTokenPolicy

from .controller import encode_contexts, fit
from .protocol import TASK, WORKERS, episode
from .suite_collect import SPLITS
from .tasks import case_id, cases, task_for
from .worker import ask

STRATEGIES = (
    "astra",
    "fable",
    "astra-test",
    "fable-test",
    "untrained",
    "dockyard-trained",
    "suite-trained",
)


def contexts(records, split):
    def key(name, options, seed, worker):
        return name, json.dumps(options, sort_keys=True), seed, worker

    lookup = {
        key(r["environment"], r["options"], r["seed"], r["worker"]): r for r in records
    }
    starts = [(name, opts, seed) for name, opts in cases() for seed in SPLITS[split]]
    expected = {key(n, o, s, w) for n, o, s in starts for w in WORKERS}
    if set(lookup) != expected or len(records) != len(expected):
        raise ValueError(f"Expected exactly one record per worker and {split} start")
    for name, opts, seed in starts:
        yield name, opts, seed, {w: lookup[key(name, opts, seed, w)] for w in WORKERS}


def totals(runs):
    return {
        "episodes": len(runs),
        "wins": sum(r["trace"]["verdict"]["score"] for r in runs),
        "calls": sum(r["worker_calls"] for r in runs),
        "tests": sum(r["tests"] for r in runs),
        "revisions": sum(r["worker_calls"] - 1 for r in runs),
        "mean_utility": round(sum(r["utility"] for r in runs) / len(runs), 4),
        "reasons": dict(Counter(r["trace"]["verdict"]["reason"] for r in runs)),
        "first_workers": dict(Counter(r["events"][0]["worker"] for r in runs)),
    }


def summarize(rows):
    return {
        "strategies": {
            s: totals([r for r in rows if r["strategy"] == s]) for s in STRATEGIES
        },
        "variants": [
            {
                "environment": n,
                "options": o,
                "strategies": {
                    s: totals(
                        [
                            r
                            for r in rows
                            if r["strategy"] == s
                            and r["environment"] == n
                            and r["options"] == o
                        ]
                    )
                    for s in STRATEGIES
                },
            }
            for n, o in cases()
        ],
    }


def evaluate(driver, test, dockyard_checkpoint, checkpoint, output):
    rows = []
    for strategy in STRATEGIES:
        if strategy in ("dockyard-trained", "suite-trained"):
            driver.restore(
                dockyard_checkpoint if strategy == "dockyard-trained" else checkpoint
            )
        for name, opts, seed, workers in contexts(test, "test"):
            task = task_for(name, opts)
            recorded = {
                reply["request_hash"]: reply
                for w in workers.values()
                for reply in (w["first"], w["revision"])
                if reply
            }

            def worker_call(w, p, image, schema, recorded=recorded):
                return ask(w, p, image, schema, recorded=recorded)

            def choose(image, prompt):
                return driver.act(driver.encode(image, prompt))

            route = (
                "trained"
                if strategy in ("dockyard-trained", "suite-trained")
                else strategy
            )
            row = episode(
                case_id(name, opts), seed, route, choose, worker_call, task=task
            )
            row.update(strategy=strategy, environment=name, options=opts)
            # The full response is already in the test corpus under this hash.
            for event in row["events"]:
                if "reply" in event:
                    event["request_hash"] = event.pop("reply")["request_hash"]
            row["trace"]["policy"] = f"{strategy} · {row['events'][0]['worker']}"
            rows.append(row)
        print(
            strategy, totals([r for r in rows if r["strategy"] == strategy]), flush=True
        )
    report = summarize(rows)
    (output / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output / "variants.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["environment", "options", "starts", *STRATEGIES])
        for v in report["variants"]:
            writer.writerow(
                [
                    v["environment"],
                    json.dumps(v["options"]),
                    len(SPLITS["test"]),
                    *(v["strategies"][s]["wins"] for s in STRATEGIES),
                ]
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--practice", type=Path)
    source.add_argument("--checkpoint", type=Path)
    p.add_argument("--test", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model-path", type=Path)
    p.add_argument(
        "--dockyard-checkpoint",
        type=Path,
        default=Path("evals/orchestration/controller.safetensors"),
    )
    args = p.parse_args()
    if args.checkpoint and not args.test:
        p.error("--checkpoint requires --test")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    driver = ActionTokenPolicy(args.model_path, "AB", TASK)
    checkpoint = args.checkpoint
    if args.practice:
        practice = json.loads(args.practice.read_text())
        features, roots = encode_contexts(
            driver,
            (
                (task_for(n, o), case_id(n, o), s, workers)
                for n, o, s, workers in contexts(practice, "practice")
            ),
        )
        checkpoint = args.output / "controller.safetensors"
        training = fit(driver, features, roots, checkpoint)
        print("practice", training, flush=True)
        (args.output / "training.json").write_text(
            json.dumps(training, indent=2) + "\n"
        )
    if args.test:
        evaluate(
            driver,
            json.loads(args.test.read_text()),
            args.dockyard_checkpoint,
            checkpoint,
            args.output,
        )


if __name__ == "__main__":
    main()
