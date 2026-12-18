"""Run models on the environments that need more than one image or one reply.

Dockyard3D is driven one command at a time from the cab view. Maze is sent as text alone, Shuffle as every frame in order, Keysound as spectrogram pages
(labelled calibration, then the stretch to transcribe) and Poker as one call per hand that
carries the earlier hands and their reveals.

    python -m worlds.bench.extra anthropic:claude-opus-5-5 --take ~/takes/phone
"""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
import requests
from PIL import Image, ImageDraw

import worlds  # noqa: F401
from truckpark.env import CASES
from truckpark.tool import DRIVE_TOOL
from truckpark.train import LIMIT
from worlds.fonts import sans
from worlds.keysound import KEYS, spectrogram
from worlds.poker.evaluate import SYSTEM_PROMPT, _hand_prompt, _reveal_feedback
from worlds.poker.render import render_hand

from .models import ask
from .site import short

MAZES = ((10, 15), (25, 40), (60, 100), (250, 400))  # cells; the last is the default
TABLES = (
    {"cards": 3, "swaps": 5, "pace": 6},
    {"cards": 5, "swaps": 20, "pace": 3},  # the default
)
PAGE, LABEL = (
    8.0,
    28,
)  # seconds of sound per spectrogram page, pixels for its key labels
CAB_GOAL = (
    "You are in the driver's seat of an orange tractor pulling a white trailer. Reverse the "
    "trailer into Receiving Bay 01, the bay with green guide lines, until its rear corners "
    "reach the white stripe across the guides, centred, then brake and hold still for one "
    "second. Touch nothing. The picture is the windshield with the left and right side "
    "mirrors above the wide-angle mirrors; the mirrors look backwards along the trailer. "
    "Each command sets the front wheels (positive steers left), the speed (negative "
    "reverses, zero brakes) and how long to hold it. Speed and steering change gradually. "
    "You may pull forward to correct."
)
FAILED_CALL = (
    requests.RequestException,
    RuntimeError,
    KeyError,
    OSError,
    subprocess.SubprocessError,
)


def field(name, kind, **more):
    return {
        "type": "object",
        "properties": {name: {"type": kind, **more}},
        "required": [name],
        "additionalProperties": False,
    }


def dockyard3d(model, cache, case, seed):
    """Drive from the cab picture alone: one command per call, no coordinates."""
    env = gym.make("Whim/Dockyard3D-v0").unwrapped
    frame, info = env.reset(seed=seed, options={"case": case})
    schema = {**DRIVE_TOOL["parameters"]}
    drives, used = (
        [],
        {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0},
    )
    reply, done = {}, False
    while not done and len(drives) < LIMIT:
        prompt = (
            f"{CAB_GOAL}\nCommand {len(drives) + 1} of at most {LIMIT}; "
            f"{info['elapsed']} s driven. Your commands so far, in order: {json.dumps(drives)}. "
            "Call submit_plan with the next command."
        )
        reply = ask(model, prompt, Image.fromarray(frame), schema, cache, budget=4096)
        used = {k: round(v + (reply[k] or 0), 6) for k, v in used.items()}
        drive = [reply["proposal"].get(k) for k in schema["required"]]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in drive):
            info = info | {"reason": "sent no command"}
            break
        if not env.action_space.contains(np.asarray(drive, dtype=np.float32)):
            info = info | {"reason": "command outside the limits"}
            break
        drives.append(drive)
        frame, _, ended, late, info = env.step(drive)
        done = ended or late
    reason = "call limit" if info["reason"] == "driving" else info["reason"]
    reply = {"request_hash": reply.get("request_hash")} | used
    return float(info["success"]), reason, reply, {"case": case, "actions": drives}


def maze(model, cache, cells, seed):
    rows, cols = cells
    env = gym.make("Whim/Maze-v0", rows=rows, cols=cols).unwrapped
    drawing, info = env.reset(seed=seed)
    prompt = (
        f"{info['statement']} The drawing has {info['lines']} lines of {info['width']} "
        f"characters. Call submit_plan with the whole walk in `walk`.\n\n{drawing}"
    )
    reply = ask(model, prompt, None, field("walk", "string"), cache)
    walk = reply["proposal"].get("walk")
    walk = walk.strip().upper() if isinstance(walk, str) else ""
    *_, verdict = env.step(walk[: env.action_space.max_length])
    extra = {"steps": verdict["steps"], "shortest": verdict["shortest"]}
    return float(verdict["success"]), verdict["reason"], reply, extra


def shuffle(model, cache, table, seed):
    env = gym.make("Whim/Shuffle-v0", **table).unwrapped
    video, info = env.reset(seed=seed)
    prompt = (
        f"{info['statement']} The {info['frames']} pictures are the video's frames in order, "
        f"{info['fps']} per second. There are {info['cards']} places. "
        "Call submit_plan with the number in `place`."
    )
    frames = [Image.fromarray(frame) for frame in video]
    reply = ask(model, prompt, frames, field("place", "integer"), cache)
    place = reply["proposal"].get("place")
    if isinstance(place, bool) or place not in range(table["cards"]):
        return 0.0, "named no place", reply, {}
    *_, verdict = env.step(place)
    return float(verdict["success"]), verdict["reason"], reply, {"picked": place}


def pages(audio, rate, presses=()):
    """Spectrograms of consecutive stretches, with each known key written above its click."""
    size, sheets = int(PAGE * rate), []
    for start in range(0, len(audio), size):
        sound = audio[start : start + size]
        width = max(64, round(960 * len(sound) / size))
        sheet = Image.new("RGB", (960, 256 + LABEL), "white")
        sheet.paste(Image.fromarray(spectrogram(sound, rate, width)), (0, LABEL))
        draw = ImageDraw.Draw(sheet)
        for at, key in presses:
            x = (at * rate - start) / size * 960
            if 0 <= x < 960:
                draw.text((x, LABEL // 2), key, "black", sans(20, True), anchor="mm")
                draw.line((x, LABEL - 4, x, LABEL), "black")
        sheets.append(sheet)
    return sheets


def keysound(model, cache, take, part):
    env = gym.make("Whim/Keysound-v0", take=take).unwrapped
    audio, info = env.reset(seed=0, options={"part": part})
    rate, known = info["sample_rate"], info["calibration"]
    learn = pages(known["audio"], rate, known["presses"])
    test = pages(audio[: info["samples"]], rate)
    prompt = (
        "These pictures are spectrograms of a microphone recording of someone typing, read "
        f"left to right, {PAGE:g} seconds per picture, low pitch at the bottom. "
        f"The first {len(learn)} pictures are practice typing: the key pressed is written "
        f"above each click. The last {len(test)} pictures are one unlabelled stretch of "
        f"{info['keys']} key presses on the same keyboard. Name every key pressed in that "
        "stretch, in order, as lowercase letters. Call submit_plan with them in `keys`."
    )
    reply = ask(model, prompt, learn + test, field("keys", "string"), cache)
    keys = reply["proposal"].get("keys")
    keys = (
        "".join(k for k in keys.lower() if k in KEYS) if isinstance(keys, str) else ""
    )
    *_, accuracy, _, _, verdict = env.step(keys)
    return accuracy, verdict["reason"], reply, {"heard": keys, "typed": env.answer}


def poker(model, cache):
    """Every hand of the match: (score, reason, reply, details) per hand."""
    env = gym.make("Whim/PokerShowdown-v0").unwrapped
    table, info = env.reset(seed=0)
    shown, told, over = [], SYSTEM_PROMPT.rpartition(" Always")[0], False
    while not over:
        shown.append(Image.fromarray(table))
        told += (
            f"\n\nPicture {len(shown)}: the masked storyboard.\n{_hand_prompt(info)}"
        )
        prompt = told + " Call submit_plan with 0 or 1 in `winner`."
        hand = info["hand_index"]
        reply = ask(
            model, prompt, list(shown), field("winner", "integer", enum=[0, 1]), cache
        )
        pick = reply["proposal"].get("winner")
        table, reward, over, _, info = env.step(1 if pick == 1 else 0)
        reveal = info["last_reveal"]
        reason = "no pick" if pick not in (0, 1) else f"picked {pick}"
        yield (
            float(reward) if pick in (0, 1) else 0.0,
            f"{reason}, winner {reveal['winner']}",
            reply,
            {"hand": hand},
        )
        if reveal.get("revealed_image"):
            reveal_img = Image.open(reveal["revealed_image"]).convert("RGB")
        else:
            reveal_img = Image.fromarray(
                render_hand(
                    env.session_hands[hand],
                    reveal=True,
                    predicted=reveal["predicted"],
                )
            )
        shown.append(reveal_img)
        said = _reveal_feedback(reveal)[-1]["text"]
        told += f"\nYou picked {pick}.\n\nPicture {len(shown)}: the reveal.\n{said}"


def jobs(take):
    for case in CASES:
        for seed in range(3):
            yield (
                "dockyard3d",
                case,
                seed,
                partial(dockyard3d, case=case, seed=seed),
            )
    for cells in MAZES:
        for seed in range(3):
            yield (
                "maze",
                f"{cells[0]}x{cells[1]}",
                seed,
                partial(maze, cells=cells, seed=seed),
            )
    for table in TABLES:
        name = f"{table['cards']}cards-{table['swaps']}swaps"
        for seed in range(10):
            yield "shuffle", name, seed, partial(shuffle, table=table, seed=seed)
    for part in ("sentences", "random") if take else ():
        yield "keysound", part, 0, partial(keysound, take=take, part=part)
    yield "poker", "match", 0, poker


def attempt(model, cache, job):
    name, variant, seed, play = job
    row = {"model": model, "environment": name, "variant": variant, "seed": seed}
    rows = []
    try:
        played = play(model, cache)
        for score, reason, reply, extra in [played] if name != "poker" else played:
            keep = ("request_hash", "input_tokens", "output_tokens", "cost", "seconds")
            rows.append(
                row
                | {"score": score, "reason": reason}
                | extra
                | {k: reply[k] for k in keep}
            )
    except FAILED_CALL as error:  # a provider failure is a recorded loss, not a crash
        problem = f"no reply: {type(error).__name__}: {str(error)[:200]}"
        rows.append(row | {"score": 0.0, "reason": problem, "error": True})
    return rows


def table(folder):
    """Mean score per model and variant from every saved run, as Markdown."""
    runs = {}
    for path in sorted(Path(folder).glob("*.jsonl")):
        for row in map(json.loads, path.read_text().splitlines()):
            column = runs.setdefault((row["environment"], row["variant"]), {})
            column.setdefault(short(row["model"]), []).append(row)
    models = sorted({m for column in runs.values() for m in column})
    lines = ["| Environment | Variant | " + " | ".join(models) + " |"]
    lines.append("|---|---|" + "---:|" * len(models))
    for (name, variant), column in runs.items():
        cells = []
        for model in models:
            rows = column.get(model, [])
            mean = sum(r["score"] for r in rows) / max(len(rows), 1)
            cells.append(f"{mean:.0%} of {len(rows)}" if rows else "")
        lines.append(f"| {name} | {variant} | " + " | ".join(cells) + " |")
    spent = {m: 0.0 for m in models}
    for column in runs.values():
        for model, rows in column.items():
            spent[model] += sum(r.get("cost") or 0 for r in rows)
    lines.append(
        "| cost | all | " + " | ".join(f"${spent[m]:.2f}" for m in models) + " |"
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument(
        "models", nargs="*", help="provider:name; none rewrites the table"
    )
    parser.add_argument("--output", type=Path, default=Path("evals/extra"))
    parser.add_argument("--env", action="append", help="limit to these environments")
    parser.add_argument(
        "--take", type=Path, help="a Keysound take; skipped without one"
    )
    parser.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args()
    todo = [job for job in jobs(args.take) if not args.env or job[0] in args.env]
    args.output.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        play = partial(attempt, model, args.output / "replies")
        with ThreadPoolExecutor(args.parallel) as pool:
            rows = [row for rows in pool.map(play, todo) for row in rows]
        slug = model.replace(":", "-").replace("/", "-").replace(" ", "-")
        path = args.output / f"{slug}.jsonl"
        kept = []
        if path.exists() and args.env:
            old = map(json.loads, path.read_text().splitlines())
            kept = [row for row in old if row["environment"] not in args.env]
        path.write_text("".join(json.dumps(r) + "\n" for r in kept + rows))
        spent = sum(r.get("cost") or 0 for r in rows)
        failed = sum("error" in r for r in rows)
        print(
            f"{model}: {sum(r['score'] for r in rows):.1f}/{len(rows)}, ${spent:.2f}, {failed} failed calls"
        )
    (args.output / "results.md").write_text(table(args.output))


if __name__ == "__main__":
    main()
