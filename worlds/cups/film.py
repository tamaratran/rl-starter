"""Film a saved trick with the model's pick and check it grades as it was recorded.

python -m worlds.cups.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.cups.film --preview worlds/cups/preview.gif
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from worlds.dockyard3d.film import encode
from worlds.headless.views import AMBER, INK, chip

from . import HEIGHT, WIDTH, Cups, load_real

FPS = 10
SIZE = (WIDTH * 2, HEIGHT * 2)


def trick(variant):
    """The table settings named by a saved row, such as `7cups-24swaps` or `real-cat-r1`."""
    if variant.startswith("real-"):
        return {"clip": variant.removeprefix("real-")}
    cups, swaps = (int(part.rstrip("cupswa")) for part in variant.split("-"))
    if cups == 3:
        pace = 4
    elif swaps >= 48:
        pace = 1
    elif swaps >= 18:
        pace = 2
    else:
        pace = 3
    return {"cups": cups, "swaps": swaps, "pace": pace}


def clip_fps(variant):
    cfg = trick(variant)
    return int(load_real(cfg["clip"])[2]["fps"]) if "clip" in cfg else FPS


def pictures(row, name):
    """The frames the model was sent, then the cup it picked lifted, with the verdict."""
    env = Cups(**trick(row["variant"]))
    video, _ = env.reset(seed=row["seed"])

    def shot(frame, note, color=INK):
        image = Image.fromarray(frame).resize(SIZE, Image.Resampling.LANCZOS)
        chip(image, 12, 12, name, size=17)
        chip(image, SIZE[0] - 12, 12, note, right=True, color=color, size=17)
        return image

    fps = clip_fps(row["variant"])
    for count, frame in enumerate(video, 1):
        yield shot(frame, f"Frame {count} of {len(video)}")
    yield from [shot(video[-1], "Which cup?")] * fps
    if "picked" not in row:
        if row["score"]:
            raise ValueError("The row has a score but no pick")
        yield from [shot(video[-1], row["reason"].capitalize(), AMBER)] * (fps * 2)
        return
    *_, verdict = env.step(row["picked"])
    if float(verdict["success"]) != row["score"]:
        raise ValueError(
            f"The trick regraded as {verdict['success']}, saved as {row['score']}"
        )
    note = f"Picked place {row['picked']}: {verdict['reason']}"
    end = shot(env.render(), note, "#a7dbb5" if verdict["success"] else AMBER)
    yield from [end] * (fps * 2)


def film(row, name, path):
    fps = clip_fps(row["variant"])
    return encode(
        (np.asarray(p).tobytes() for p in pictures(row, name)), path, SIZE, fps
    )


def preview(path, seed=0):
    """One trick with the right cup lifted at the end, as a small GIF."""
    env = Cups()
    env.reset(seed=seed)
    row = {
        "seed": seed,
        "variant": f"{env.cups}cups-{env.swaps}swaps",
        "picked": env.place,
        "score": 1.0,
    }
    shots = [p.resize((WIDTH, HEIGHT)).quantize(96) for p in pictures(row, "Answer")]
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
        "--preview", type=Path, help="write the answer to one trick here instead"
    )
    args = parser.parse_args()
    if args.preview:
        return print(preview(args.preview))
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "cups" and "error" not in row:
            path = args.output / f"{row['variant']}-{row['seed']}.mp4"
            print(film(row, args.name or row["model"], path))


if __name__ == "__main__":
    main()
