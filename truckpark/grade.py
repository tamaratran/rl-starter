"""Replay the submitted drive calls. Ignore any score claimed by the driver."""

import argparse
import json
from pathlib import Path

from .env import DockyardEnv
from .tool import drive


def replay(attempt):
    env = DockyardEnv()
    frame, info = env.reset(seed=attempt["seed"], options={"case": attempt["case"]})
    for command in attempt["actions"]:
        if env.done:
            break
        frame, _, _, _, info = drive(env, **command)
    reason = info["reason"] if env.done else "incomplete"
    if not env.done and info["calls"] == attempt.get("task", {}).get("max_drives"):
        reason = "call limit"
    return frame, {
        **info,
        "score": int(info["success"]),
        "reason": reason,
    }


def grade(attempt):
    return replay(attempt)[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("attempt", type=Path)
    args = parser.parse_args()
    print(json.dumps(grade(json.loads(args.attempt.read_text())), indent=2))
