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
import numpy as np
import requests
from PIL import Image

import worlds  # noqa: F401
from worlds.backwards import LIMIT, MODES
from worlds.backwards.tasks import EXERCISES
from worlds.cameraman.moving import HIGH, KEYS, LOW, WORST
from worlds.orchestration.tasks import case_id, cases, task_for

from .models import ask, calls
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


LOOKS = 5  # camera paths the model may try on each cut; the last one is recorded
SETTING = {
    "type": "object",
    "properties": {
        "pan": {"type": "number"},
        "tilt": {"type": "number"},
        "zoom": {"type": "number"},
    },
    "required": ["pan", "tilt", "zoom"],
    "additionalProperties": False,
}
CAMERA = {
    "type": "object",
    "properties": {
        "settings": {
            "type": "array",
            "items": SETTING,
            "minItems": KEYS,
            "maxItems": KEYS,
        },
        "record": {"type": "boolean"},
    },
    "required": ["settings", "record"],
    "additionalProperties": False,
}
VIEWFINDER = (
    "You are the camera operator for a dance video. The real video has six cuts, "
    "each following a different dancer, and the real camera kept moving: it pushed "
    "in and pulled back during every cut. You film the same dance in a 3D office "
    "where six drawn dancers stand side by side along a stage, each dressed like "
    "one cut's lead, in no particular order along it. Your goal is a recording "
    "that looks like the real video: on every frame the drawn dancer dressed like "
    "that cut's lead should sit in the same place and at the same size as the "
    "real dancer.\n"
    "This is cut {cut} of 6. Each picture has two rows of {keys} frames, evenly "
    "spaced from the first frame of the cut (left) to the last (right): the top "
    "row is the real video, the bottom row is what your camera saw at the same "
    "moments. {pictures}\n"
    "You set the camera at those {keys} moments and it glides in straight lines "
    "between them. Pan runs from {low[0]} to {high[0]} and increases to the "
    "right, one unit per dancer; tilt runs from {low[1]} to {high[1]} and "
    "increases downward; zoom runs from {low[2]} to {high[2]} and magnifies. "
    "Your camera is now at {now}, as [pan, tilt, zoom] for each moment. "
    "{recorded}Call submit_plan with `settings`: {keys} camera settings, first "
    "moment to last. With `record` false you are shown the camera at those "
    "settings; with `record` true the cut is filmed with them. {left}\n"
    "Your score runs from 0 to 1 and is the average over every frame of all six "
    "cuts. A frame scores 1 when the dancer sits exactly where the real dancer "
    "does, and falls to 0 once the dancer is {worst:.0%} of the frame diagonal "
    "away or more."
)


def cameraman(model, options, seed, cache):
    """A viewfinder: try a camera path and look, then record, cut by cut."""
    env = gym.make("Whim/Cameraman-v2").unwrapped
    frame, _ = env.reset(seed=seed, options=options)
    used = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0}
    reply, looks = {}, []
    lost = {"score": 0, "reason": "sent no camera"}
    verdict = lost
    for cut in range(1, 7):
        tried, seen = [], []
        for look in range(LOOKS):
            last = look == LOOKS - 1
            now = np.round(env.camera, 2).tolist()
            prompt = VIEWFINDER.format(
                cut=cut,
                keys=KEYS,
                low=LOW,
                high=HIGH,
                now=now,
                worst=WORST,
                pictures="The pictures are your looks at this cut in order, taken at "
                f"{tried + [now]}; the last is the camera now."
                if tried
                else "This is your first look at this cut.",
                recorded=f"Earlier cuts were recorded at {np.round(env.actions, 2).tolist()}. "
                if env.actions
                else "",
                left="This is your last look at this cut: these settings are recorded."
                if last
                else f"You may look {LOOKS - 1 - look} more times before recording.",
            )
            reply = ask(model, prompt, [*seen, Image.fromarray(frame)], CAMERA, cache)
            used = {k: round(v + (reply[k] or 0), 6) for k, v in used.items()}
            reply = {"request_hash": reply["request_hash"]} | used | reply["proposal"]
            rows = reply.get("settings")
            if not isinstance(rows, list) or len(rows) != KEYS:
                return lost, reply, env.actions, looks
            if not all(isinstance(row, dict) for row in rows):
                return lost, reply, env.actions, looks
            sent = [[row.get(k) for k in ("pan", "tilt", "zoom")] for row in rows]
            if any(type(v) not in (int, float) for row in sent for v in row):
                return lost, reply, env.actions, looks
            if not env.action_space.contains(np.array(sent, dtype=np.float64)):
                return lost, reply, env.actions, looks
            if last or reply.get("record") is True:
                frame, *_, verdict = env.step(sent)
                looks.append(look + 1)
                break
            tried.append(now)
            seen.append(Image.fromarray(frame))
            env.camera = np.array(sent, dtype=np.float64)
            frame = env.render()
    return verdict, reply, env.actions, looks


def attempt(model, job, cache):
    """One attempt's result row; `requests` lists its requests in order, see `models.keep`."""
    with calls() as made:
        row = play(model, job, cache)
    return row | {"requests": made}


def play(model, job, cache):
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
            *_, verdict = env.step(program[:LIMIT] if isinstance(program, str) else "")
            row |= {"score": float(verdict["success"]), "reason": verdict["reason"]}
        elif name == "cameraman":
            verdict, reply, actions, looks = cameraman(model, options, seed, cache)
            row |= {"score": float(verdict["score"]), "reason": verdict["reason"]}
            row |= {"actions": actions, "looks": looks}
            row["world"] = "Whim/Cameraman-v2"  # an empty take does not show which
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
