"""Render a saved reversed submission being written and flipped, with its saved grade, as an animated preview."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from worlds.fonts import typeface

W, H, FPS = 720, 496, 12
ROWS, COLUMNS, SECONDS = 10, 90, 9
PAPER, PANEL, INK, MUTED, HOT, RIGHT, WRONG = (
    (24, 24, 27),
    (34, 34, 38),
    (240, 238, 232),
    (130, 128, 122),
    (240, 170, 70),
    (74, 190, 120),
    (226, 92, 76),
)


def mono(size):
    return typeface("DejaVuSansMono.ttf", size)


def code(draw, corner, text, hot=None):
    """Draw the last ROWS lines of source one cell per character. `hot` is the index of the highlighted character."""
    start = len(text)
    for _ in range(ROWS):
        start = text.rfind("\n", 0, max(start - 1, 0)) + 1
    x, y = corner
    for index in range(start, len(text)):
        char = text[index]
        if char == "\n":
            x, y = corner[0], y + 15
            continue
        if x < corner[0] + COLUMNS * 7.3:
            draw.text((x, y), char, font=mono(12), fill=HOT if index == hot else INK)
        x += 7.3


def frame(title, submitted, written, flipped, verdicts):
    image = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(image)
    draw.text((24, 16), "Backwards", font=typeface("DejaVuSans-Bold.ttf", 18), fill=INK)
    draw.text((140, 20), title, font=typeface("DejaVuSans.ttf", 13), fill=MUTED)
    for top, label in (
        (52, "the model writes, last character first"),
        (252, "the grader reverses it once"),
    ):
        draw.rounded_rectangle((24, top, W - 24, top + 190), 8, fill=PANEL)
        draw.text((36, top + 8), label, font=typeface("DejaVuSans.ttf", 12), fill=MUTED)
    taken = len(submitted) - flipped
    flipping = 0 < flipped < len(submitted)
    shown = submitted[: taken + 1 if flipping else written].replace("\n", "↵\n")
    code(draw, (36, 82), shown, hot=len(shown) - 1 if flipping else None)
    code(
        draw,
        (36, 282),
        submitted[::-1][:flipped],
        hot=flipped - 1 if flipping else None,
    )
    for place, passed in enumerate(verdicts):
        box = (36 + place * 26, 458)
        draw.ellipse((*box, box[0] + 18, box[1] + 18), fill=RIGHT if passed else WRONG)
    if verdicts:
        done = sum(verdicts)
        draw.text(
            (W - 24, 467),
            f"{done} of {len(verdicts)} test inputs correct",
            font=typeface("DejaVuSans-Bold.ttf", 14),
            fill=INK,
            anchor="rm",
        )
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("evals/backwards/runs.jsonl"))
    parser.add_argument("--task", default="stack-machine")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("preview.gif")
    )
    args = parser.parse_args()
    runs = [json.loads(line) for line in args.runs.read_text().splitlines()]
    run = next(r for r in runs if r["task"] == args.task and r["mode"] == "reversed")
    verdicts = [True] * run["passed"] + [False] * (run["tests"] - run["passed"])
    text = run["program"]
    lines = text.count("\n") + 1
    title = f"{args.task} · written by {run['worker'].title()}, {lines} lines"
    pace = max(3, len(text) // (FPS * SECONDS))
    frames = [frame(title, text, n, 0, []) for n in range(0, len(text), pace)]
    frames += [frame(title, text, len(text), 0, [])] * (FPS // 2)
    frames += [frame(title, text, len(text), n, []) for n in range(0, len(text), pace)]
    frames += [frame(title, text, len(text), len(text), [])] * (FPS // 2)
    for count in range(1, len(verdicts) + 1):
        frames += [frame(title, text, len(text), len(text), verdicts[:count])] * 2
    frames += [frames[-1]] * FPS * 3
    frames = [f.quantize(32, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=1000 // FPS,
        loop=0,
        optimize=True,
    )
    print(
        f"{args.output}: {len(frames)} frames, {args.output.stat().st_size // 1024} KB"
    )


if __name__ == "__main__":
    main()
