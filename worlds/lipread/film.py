"""Film a saved lip reading with the model's sentence and check it grades as recorded.

python -m worlds.lipread.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.lipread.film --preview worlds/lipread/preview.gif
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans

from . import FPS, SIZE, VARIANTS, LipRead

WIDE, TALL = SIZE * 2, SIZE + 48
INK, PAPER, GREEN, AMBER = (
    (236, 232, 220),
    (24, 26, 28),
    (150, 214, 170),
    (240, 180, 90),
)


def pictures(row, name):
    """The clip beside the list of sentences, then the one named and the one said."""
    env = LipRead(**VARIANTS[row["variant"]])
    video, info = env.reset(seed=row["seed"])
    picked = row.get("picked")
    verdict = None
    if picked is not None:
        *_, verdict = env.step(picked - 1)
        if float(verdict["success"]) != row["score"]:
            raise ValueError(
                f"Regraded as {verdict['success']}, saved as {row['score']}"
            )
    elif row["score"]:
        raise ValueError("The row has a score but no sentence")
    size = 15 if len(info["sentences"]) <= 8 else 12
    gap = min(40, (SIZE - 16) // len(info["sentences"]))

    def shot(frame, note, answered):
        image = Image.new("RGB", (WIDE, TALL), PAPER)
        image.paste(Image.fromarray(frame), (0, 0))
        draw = ImageDraw.Draw(image)
        for n, each in enumerate(info["sentences"]):
            color = INK
            if answered and n == env.said:
                color = GREEN
            elif answered and picked is not None and n == picked - 1:
                color = AMBER
            draw.text(
                (SIZE + 14, 12 + n * gap),
                f"{n + 1}. {each}",
                color,
                sans(size, color != INK),
            )
        draw.text((14, SIZE + 24), name, INK, sans(17, True), anchor="lm")
        draw.text((WIDE - 14, SIZE + 24), note, INK, sans(17), anchor="rm")
        return image

    for count, frame in enumerate(video, 1):
        yield shot(frame, f"Frame {count} of {len(video)}, no sound", False)
    yield from [shot(video[-1], "Which sentence?", False)] * FPS
    note = (
        row["reason"].capitalize()
        if verdict is None
        else verdict["reason"].capitalize()
    )
    yield from [shot(video[-1], note, True)] * (FPS * 3)


def film(row, name, path):
    frames = (np.asarray(p).tobytes() for p in pictures(row, name))
    return encode(frames, path, (WIDE, TALL), FPS)


def preview(path):
    env = LipRead(**VARIANTS["8-similar"])
    env.reset(seed=0)
    row = {"variant": "8-similar", "seed": 0, "picked": env.said + 1, "score": 1.0}
    shots = [p.quantize(96) for p in pictures(row, "A perfect lip reader")]
    shots[0].save(
        path, save_all=True, append_images=shots[1:], duration=1000 // FPS, loop=0
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rows", nargs="?", type=Path)
    parser.add_argument("out", nargs="?", type=Path)
    parser.add_argument("--name", default="Model")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    if args.preview:
        preview(args.preview)
        return
    for line in args.rows.read_text().splitlines():
        row = json.loads(line)
        if row["world"] == "lipread":
            film(
                row, args.name, args.out / f"lipread-{row['variant']}-{row['seed']}.mp4"
            )


if __name__ == "__main__":
    main()
