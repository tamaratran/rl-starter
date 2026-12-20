"""Film a saved set of replies page by page and check it grades as it was recorded.

python -m worlds.inbox.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.inbox.film --preview worlds/inbox/preview.gif
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans
from worlds.headless.views import AMBER, INK

from . import LETTERS, VARIANTS, Inbox, view
from .page import HEIGHT, WIDTH, pages

FPS = 1
BAR = 60
SIZE = (WIDTH, HEIGHT + BAR)


def pictures(row, name):
    """Each batch as it loaded and was answered, then the whole inbox and what was erased."""
    env = Inbox(**VARIANTS[row["variant"]])
    _, info = env.reset(seed=row["seed"])
    loaded, low, replies = [], 0, row["replies"]
    for size in env.size[2]:
        loaded.append((info["pages"], low, replies[low : low + size]))
        low += size
        *_, info = env.step(replies[low - size : low])
    verdict = info
    if float(verdict["success"]) != row["score"]:
        raise ValueError(
            f"The replies regraded as {verdict['success']}, saved as {row['score']}"
        )
    puzzle = env.puzzle
    choices = [LETTERS.index(c) for c in replies]
    sent = [verdict["happened"][email["cause"]] for email in puzzle["emails"]]

    def shot(page, note, color=INK):
        image = Image.new("RGB", SIZE, "#171819")
        image.paste(Image.fromarray(page), (0, 0))
        d = ImageDraw.Draw(image)
        d.text(
            (16, HEIGHT + BAR // 2), name, font=sans(18, True), fill=INK, anchor="lm"
        )
        d.text(
            (WIDTH - 16, HEIGHT + BAR // 2),
            note,
            font=sans(18, True),
            fill=color,
            anchor="rm",
        )
        return image

    seen = 0
    for number, (shots, low, reply) in enumerate(loaded, 1):
        note = f"Batch {number} of {len(loaded)} loads"
        for page in shots[max(seen - 1, 0) :]:
            yield from [shot(page, note)] * 2
        seen = len(shots)
        answered = pages(
            view(puzzle, low + len(reply)), choices, answered=low + len(reply)
        )
        yield shot(answered[-1], f"Batch {number} answered {reply}, for good")
    end = verdict["reason"].capitalize()
    color = "#a7dbb5" if verdict["success"] else AMBER
    for page in pages(puzzle, choices, sent):
        yield from [shot(page, f"Replies {replies}  ·  {end}"[:95], color)] * 3


def film(row, name, path):
    return encode(
        (np.asarray(p).tobytes() for p in pictures(row, name)), path, SIZE, FPS
    )


def preview(path, seed=0, variant="12emails"):
    """A set of replies that keeps the timeline whole, as a small GIF."""
    env = Inbox(**VARIANTS[variant])
    env.reset(seed=seed)
    row = {
        "seed": seed,
        "variant": variant,
        "replies": env.puzzle["answer"],
        "score": 1.0,
    }
    shots = [
        p.resize((708, 636), Image.Resampling.LANCZOS).quantize(64)
        for p in pictures(row, "Reference")
    ]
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
        "--preview", type=Path, help="write the reference replies here instead"
    )
    args = parser.parse_args()
    if args.preview:
        return print(preview(args.preview))
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "inbox" and "replies" in row:
            path = args.output / f"{row['variant']}-{row['seed']}.mp4"
            print(film(row, args.name or row["model"], path))


if __name__ == "__main__":
    main()
