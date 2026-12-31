"""Film a saved shop move by move and check it grades as it was recorded.

python -m worlds.grocery3d.film evals/grocery3d/command-codex-gpt-6.3-astra.jsonl out/ --name "GPT-6.3 Astra"
python -m worlds.grocery3d.film --preview worlds/grocery3d/preview.gif
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from worlds.dockyard3d.film import encode
from worlds.headless.views import AMBER, INK, chip

from . import HEIGHT, MOVES, RUSH, WIDTH, Grocery3D, load_real, solve
from .scene import draw

FPS = 12
REAL_FPS = 6
SIZE = (WIDTH, HEIGHT)


def _real_clip(row):
    variant = row.get("variant", "")
    return variant.removeprefix("real-") if variant.startswith("real-") else None


def _real_pictures(row, name, clip):
    obs, reveal, meta = load_real(clip)
    w = int(meta["width"])
    env = Grocery3D(clip=clip)
    env.reset(seed=row.get("seed", 0))
    picked = row.get("picked")
    if isinstance(picked, int) and 1 <= picked <= int(meta["lanes"]):
        *_, info = env.step(picked - 1)
    else:
        info = {"success": False, "joined": None, "reason": "sent no lane"}
    if float(info["success"]) != row["score"]:
        raise ValueError(
            f"The shop regraded as {info['success']}, saved as {row['score']}"
        )

    def frame(arr, note, color=INK):
        image = Image.fromarray(arr).copy()
        chip(image, 12, 12, name, size=15)
        chip(image, w - 12, 12, note, right=True, color=color, size=15)
        return image

    obs_fps = int(meta["obs_fps"])
    for idx, arr in enumerate(obs):
        secs = idx // obs_fps
        yield frame(arr, f"Watching queues 0:{secs:02d}")
    pick_note = (
        f"Picked lane {info['joined']} ({meta['lane_names'][info['joined'] - 1]})"
        if info["joined"]
        else "Sent no lane"
    )
    yield from [frame(obs[-1], pick_note)] * (REAL_FPS + REAL_FPS // 2)
    step_s = int(meta["reveal_step_s"])
    start_s = len(obs) // obs_fps + step_s
    for idx, arr in enumerate(reveal):
        secs = start_s + idx * step_s
        yield frame(arr, f"Fast-forward +{secs}s")
    verdict = (
        f"Picked lane {info['joined']}: {info['reason']}"
        if info["joined"]
        else info["reason"].capitalize()
    )
    end = frame(reveal[-1], verdict, "#a7dbb5" if info["success"] else AMBER)
    yield from [end] * (REAL_FPS * 3)


def pictures(row, name):
    """Glide along the lanes one command at a time, then hold the verdict."""
    clip = _real_clip(row)
    if clip is not None:
        yield from _real_pictures(row, name, clip)
        return
    classic = "model" in row and "edition" not in row
    env = Grocery3D(classic=classic, **row.get("size", {}))
    _, info = env.reset(seed=row["seed"])

    def shot(x, note, color=INK):
        image = draw(env.state() | {"x": x})
        chip(image, 12, 12, name, size=17)
        chip(image, WIDTH - 12, HEIGHT - 47, note, right=True, color=color, size=17)
        return image

    yield from [shot(env.at, "Start")] * FPS
    for count, move in enumerate(row["actions"], 1):
        was = env.at
        *_, info = env.step(MOVES.index(move))
        note = f"Command {count}: {move}"
        if env.rush:
            note += f" ({info['walked']} s walked)"
        for part in np.linspace(0, 1, 7)[1:] if env.at != was else ():
            yield shot(was + (env.at - was) * part, note)
        yield from [shot(env.at, note)] * (FPS // 2)
    if float(info["success"]) != row["score"] or (
        info["joined"] and info["reason"] != row["reason"]
    ):
        raise ValueError(f"Saved shop does not replay: {info['reason']}")
    verdict = row["reason"].capitalize()
    if info["joined"]:
        verdict = f"Joined lane {info['joined']}: {row['reason']}"
    end = shot(env.at, verdict, "#a7dbb5" if info["success"] else AMBER)
    yield from [end] * (FPS * 2)


def film(row, name, path):
    clip = _real_clip(row)
    if clip is not None:
        _, _, meta = load_real(clip)
        size, fps = (int(meta["width"]), int(meta["height"])), REAL_FPS
    else:
        size, fps = SIZE, FPS
    return encode(
        (np.asarray(p).tobytes() for p in pictures(row, name)), path, size, fps
    )


def preview(path, seed=0):
    """The reference shopper, who knows every wait, as a small GIF."""
    env = Grocery3D(**RUSH)
    env.reset(seed=seed)
    actions = [MOVES[a] for a in solve(env)]
    row = {"seed": seed, "actions": actions, "score": 1.0, "reason": "fastest lane"}
    row["size"] = RUSH
    shots = [p.resize((480, 270)).quantize(96) for p in pictures(row, "Reference")]
    shots[0].save(
        path, save_all=True, append_images=shots[1:], duration=1000 // FPS, loop=0
    )
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument(
        "runs", type=Path, nargs="?", help="a model's .jsonl from worlds.bench.extra"
    )
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--name", help="label for the model; its id by default")
    parser.add_argument(
        "--preview", type=Path, help="write the reference shop here instead"
    )
    args = parser.parse_args()
    if args.preview:
        return print(preview(args.preview))
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "grocery3d" and (
            "actions" in row or _real_clip(row) is not None
        ):
            slug = (
                f"{row['variant']}-{row['seed']}"
                if _real_clip(row) is not None
                else f"{row['seed']}-large"
                if row.get("size", {}).get("lanes")
                else str(row["seed"])
            )
            path = args.output / f"{slug}.mp4"
            print(film(row, args.name or row["model"], path))


if __name__ == "__main__":
    main()
