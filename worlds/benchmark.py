"""Evaluate frozen policies before and after training. Save every independently graded trace."""

import argparse
import json
from pathlib import Path

from truckpark.physics import CASES as YARDS
from worlds.headless import SCENARIOS, collect, replay
from worlds.hotel import RATES
from worlds.train_policies import TRAINERS


def variants(name):
    if name in TRAINERS:
        return TRAINERS[name].OPTIONS
    if name == "dockyard":
        return [{"case": case} for case in YARDS]
    if name == "pyraminx":
        return [{"depth": depth} for depth in (3, 5, 7)]
    if name == "hotel":
        return [{"rate": rate} for rate in RATES]
    return [SCENARIOS[name].options]


def benchmark(output, first_seed=810000, count=25):
    if first_seed < 0 or count < 1:
        raise ValueError("Use a nonnegative first seed and a positive episode count")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with (output / "traces.jsonl").open("w") as log:
        for name in SCENARIOS:
            for options in variants(name):
                row = {"environment": name, "options": options, "episodes": count}
                for stage in ("before", "after"):
                    wins = 0
                    for seed in range(first_seed, first_seed + count):
                        trace = collect(
                            name, seed, untrained=stage == "before", options=options
                        )
                        trace["verdict"] = replay(trace)
                        log.write(json.dumps(trace) + "\n")
                        wins += trace["verdict"]["score"]
                    row[stage] = wins
                rows.append(row)
                print(row, flush=True)
    report = {"first_seed": first_seed, "seeds_per_variant": count, "results": rows}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=25)
    parser.add_argument("--first-seed", type=int, default=810000)
    args = parser.parse_args()
    benchmark(args.output, args.first_seed, args.count)
