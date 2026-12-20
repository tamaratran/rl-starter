"""Film a saved reading with the model's page and check it grades as it was recorded.

python -m worlds.eyeread.film evals/codex/command-codex-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.eyeread.film --preview worlds/eyeread/preview.gif
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from worlds.dockyard3d.film import encode
from worlds.headless.views import AMBER, INK, chip

from . import HEIGHT, VARIANTS, WIDTH, EyeRead, load_real

SIZE = (WIDTH * 2, HEIGHT * 2)


def pictures(row, name):
    """The frames the model was sent, then the page it named beside the page read."""
    env = EyeRead(**VARIANTS[row["variant"]])
    video, info = env.reset(seed=row["seed"])
    fps = info["fps"]

    def shot(frame, note, color=INK):
        image = Image.fromarray(frame).resize(SIZE, Image.Resampling.LANCZOS)
        chip(image, 12, 12, name, size=17)
        chip(image, SIZE[0] - 12, 12, note, right=True, color=color, size=17)
        return image

    for count, frame in enumerate(video, 1):
        yield shot(frame, f"Frame {count} of {len(video)}")
    yield from [shot(video[-1], "Which page?")] * fps
    if "picked" not in row:
        if row["score"]:
            raise ValueError("The row has a score but no page")
        yield from [shot(video[-1], row["reason"].capitalize(), AMBER)] * (fps * 3)
        return
    *_, verdict = env.step(info["numbers"].index(row["picked"]))
    if float(verdict["success"]) != row["score"]:
        raise ValueError(
            f"The reading regraded as {verdict['success']}, saved as {row['score']}"
        )
    board = Image.fromarray(env.render()).resize(SIZE, Image.Resampling.LANCZOS)
    chip(board, 12, SIZE[1] - 44, name, size=17)
    color = "#a7dbb5" if verdict["success"] else AMBER
    note = verdict["reason"].capitalize()
    chip(board, SIZE[0] - 12, SIZE[1] - 44, note, right=True, color=color, size=17)
    yield from [board] * (fps * 3)


def clip_fps(variant):
    return int(load_real(VARIANTS[variant]["clip"])[1]["fps"])


def film(row, name, path):
    fps = clip_fps(row["variant"])
    return encode(
        (np.asarray(p).tobytes() for p in pictures(row, name)), path, SIZE, fps
    )


def preview(path, seed=0):
    """The clip with the right page named at the end, as a small GIF."""
    env = EyeRead()
    _, info = env.reset(seed=seed)
    row = {
        "seed": seed,
        "variant": "real-srijit",
        "picked": info["numbers"][env.read],
        "score": 1.0,
    }
    shots = [
        p.resize((480, 270), Image.Resampling.LANCZOS).quantize(64)
        for p in pictures(row, "Answer")
    ]
    shots[0].save(
        path,
        save_all=True,
        append_images=shots[1:],
        duration=1000 // info["fps"],
        loop=0,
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
        "--preview", type=Path, help="write the answer to one reading here instead"
    )
    args = parser.parse_args()
    if args.preview:
        return print(preview(args.preview))
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "eyeread" and "error" not in row:
            path = args.output / f"{row['variant']}-{row['seed']}.mp4"
            print(film(row, args.name or row["model"], path))


if __name__ == "__main__":
    main()
