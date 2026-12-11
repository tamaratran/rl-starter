"""Run one or all policies, or render an existing action log."""

import argparse
import json
from pathlib import Path

import numpy as np

from worlds.train_policies import TRAINERS

from . import REPLAY_SCENARIOS, SCENARIOS, collect, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--env", choices=SCENARIOS, help="Default: run all policies")
    mode.add_argument("--replay", type=Path, help="Regrade a saved JSON trace")
    parser.add_argument(
        "--output", required=True, type=Path, help="A new output directory"
    )
    parser.add_argument(
        "--seed", type=int, help="Override each environment's example seed"
    )
    parser.add_argument(
        "--no-video", action="store_true", help="Save only actions and grades"
    )
    parser.add_argument(
        "--untrained",
        action="store_true",
        help="Use the same policy before reward updates",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="Use a locally trained Grocery, Shop, Marble or Cameraman checkpoint",
    )
    args = parser.parse_args()
    if args.weights and (args.env not in TRAINERS or args.untrained):
        parser.error(
            "--weights requires --env grocery, shop, marble or cameraman and a trained run"
        )
    parameters = np.load(args.weights, allow_pickle=False) if args.weights else None
    if args.replay and args.untrained:
        parser.error("A replay uses the actions in its log")
    if args.replay and args.seed is not None:
        parser.error("A replay uses the seed in its action log")
    if args.seed is not None and args.seed < 0:
        parser.error("Use a nonnegative seed")
    if args.replay:
        traces = [json.loads(args.replay.read_text())]
    else:
        traces = (
            collect(name, args.seed, untrained=args.untrained, parameters=parameters)
            for name in ([args.env] if args.env else SCENARIOS)
        )
    args.output.mkdir(parents=True, exist_ok=False)
    all_won = True
    for trace in traces:
        name = trace["environment"]
        if name not in REPLAY_SCENARIOS:
            parser.error("Unknown environment in trace")
        if args.no_video:
            grade = replay(trace)
        else:
            from .movie import write_movie

            grade = write_movie(args.output / (name + ".mp4"), trace)
        trace["verdict"] = grade
        all_won = all_won and grade["score"] == 1
        (args.output / (name + ".json")).write_text(json.dumps(trace, indent=2) + "\n")
        print(
            f"{name}: {grade['score']}/1 ({grade['reason']}, {grade['steps']} actions)",
            flush=True,
        )
    return 0 if all_won else 1


if __name__ == "__main__":
    raise SystemExit(main())
