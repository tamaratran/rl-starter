"""Independently regrade every strategy and render the first suite-controller seed per variant."""

import argparse
import json
from pathlib import Path

from worlds.headless import replay
from worlds.headless.movie import write_movie
from worlds.shop import Task


def label(options):
    if "task" in options:
        return Task(options["task"]).name.lower()
    if "depth" in options:
        return f"depth-{options['depth']}"
    return options.get("case") or options.get("rate") or "default"


def verify(rows, output=None):
    first = {}
    for r in rows:
        trace = r["trace"]
        if replay(trace) != trace["verdict"]:
            raise ValueError(
                f"Replay disagreed: {r['strategy']} {trace['environment']} {trace['seed']}"
            )
        if r["strategy"] == "suite-trained":
            key = trace["environment"], label(trace["options"])
            if key not in first or trace["seed"] < first[key]["seed"]:
                first[key] = trace
    if output:
        for (env, variant), trace in first.items():
            folder = output / env
            folder.mkdir(exist_ok=True, parents=True)
            if write_movie(folder / f"{variant}.mp4", trace) != trace["verdict"]:
                raise ValueError(f"Rendered replay disagreed: {env} {variant}")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--videos", type=Path)
    args = parser.parse_args()
    print(
        "Verified",
        verify(
            [json.loads(line) for line in args.runs.read_text().splitlines()],
            args.videos,
        ),
        "episodes",
    )
