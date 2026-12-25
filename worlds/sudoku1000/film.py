"""Film a saved round: fly from the grid, filling the frame, into the asked cells and their answers.

python -m worlds.sudoku1000.film evals/codex/command-codex-gpt-6.3-astra.jsonl out/ --name "GPT-6.3 Astra"
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans

from . import SIZE, TALL, WIDE, Sudoku1000

FPS = 20
WIDTH, HEIGHT, BAR = 960, 560, 40
FULL, CLOSE = WIDTH / SIZE, 64.0  # the grid fills the frame side to side
GREEN, RED, INK = "#7fd49a", "#ff6b6b", "#e8e9ee"


def ease(t):
    return t * t * (3 - 2 * t)


def frame(env, tint, centre, scale, note, color=INK, filled=None):
    """The grid around `centre` at `scale` pixels a cell, with numbers once they fit."""
    row, col = centre
    left, top = col + 0.5 - WIDTH / 2 / scale, row + 0.5 - HEIGHT / 2 / scale
    box = (left, top, left + WIDTH / scale, top + HEIGHT / scale)
    image = Image.new("RGB", (WIDTH, HEIGHT + BAR), "#141416")
    image.paste(
        tint.transform(
            (WIDTH, HEIGHT), Image.Transform.EXTENT, box, fillcolor="#141416"
        )
    )
    d = ImageDraw.Draw(image)
    rows = range(max(int(top), 0), min(int(box[3]) + 1, SIZE))
    cols = range(max(int(left), 0), min(int(box[2]) + 1, SIZE))
    if scale >= 10:
        for r in (*rows, rows.stop):
            y = (r - top) * scale
            wide = 3 if r % TALL == 0 else 1
            d.line((0, y, WIDTH, y), fill="#0c0c0e", width=wide)
        for c in (*cols, cols.stop):
            x = (c - left) * scale
            wide = 3 if c % WIDE == 0 else 1
            d.line((x, 0, x, HEIGHT), fill="#0c0c0e", width=wide)
    if scale >= 26:
        font = sans(int(scale * 0.34), True)
        for r in rows:
            for c in cols:
                spot = ((c - left + 0.5) * scale, (r - top + 0.5) * scale)
                asked = (r, c) in env.asked
                if asked and (r, c) in (filled or {}):
                    number, right = filled[r, c]
                    d.text(
                        spot,
                        str(number),
                        font=font,
                        anchor="mm",
                        fill=GREEN if right else RED,
                    )
                elif asked:
                    d.text(spot, "?", font=font, anchor="mm", fill="#ffd166")
                elif env.shown[r, c]:
                    d.text(spot, str(env.shown[r, c]), font=font, anchor="mm", fill=INK)
    d.rectangle((0, HEIGHT, WIDTH, HEIGHT + BAR), fill="#171819")
    d.text((16, HEIGHT + BAR / 2), note[0], font=sans(17, True), fill=INK, anchor="lm")
    d.text(
        (WIDTH - 16, HEIGHT + BAR / 2),
        note[1],
        font=sans(17, True),
        fill=color,
        anchor="rm",
    )
    return image


def pictures(row, name):
    cells, blanks = (int(part.split()[0]) for part in row["variant"].split(", "))
    env = Sudoku1000(cells=cells, blanks=blanks)
    env.reset(seed=row["seed"])
    sent = row["numbers"] if len(row["numbers"]) == cells else None
    if sent is None:  # the bench scores an answer of the wrong length as nothing
        if row["score"]:
            raise ValueError(f"The round sent {len(row['numbers'])} of {cells} numbers")
    else:
        *_, verdict = env.step(sent)
        if float(verdict["right"] / cells) != row["score"]:
            raise ValueError(f"The round regraded as {verdict['right']} of {cells} right")
    shade = (30 + env.shown.astype(np.float32) * 0.06).astype(np.uint8)
    shade[env.shown == 0] = 14
    rgb = np.stack([shade, shade, (shade * 1.12).clip(0, 255).astype(np.uint8)], -1)
    rows, cols = ({cell[i] for cell in env.asked} for i in (0, 1))
    for line in (*(rgb[r, :] for r in rows), *(rgb[:, c] for c in cols)):
        # each row and column the model is given, tinted once
        line[:, 0] = np.minimum(line[:, 0].astype(int) + 60, 255)
        line[:, 1] = np.minimum(line[:, 1].astype(int) + 30, 255)
    tint = Image.fromarray(rgb)
    whole = ((SIZE - 1) / 2, (SIZE - 1) / 2)
    filled, right = {}, 0
    title = f"{name}  ·  1000 x 1000 sudoku, {cells} cells to fill"
    yield from [frame(env, tint, whole, FULL, (title, "A million cells"))] * FPS
    if sent is None:
        note = (title, f"Sent {len(row['numbers'])} numbers, not {cells}")
        yield from [frame(env, tint, whole, FULL, note, RED)] * (3 * FPS)
        return
    last = env.asked[-1]
    for k, cell in enumerate(env.asked):
        label = f"Cell {env.names[cell]}: row {cell[0] + 1}, column {cell[1] + 1}"
        if k == 0:  # fly in from the whole grid once
            for step in range(1, 2 * FPS + 1):
                t = ease(step / (2 * FPS))
                scale = FULL * (CLOSE / FULL) ** t
                near = 1 - (1 - t) ** 3
                centre = tuple(w + (c - w) * near for w, c in zip(whole, cell, strict=True))
                yield frame(env, tint, centre, scale, (title, label), filled=filled)
        else:  # then slide from cell to cell
            before = env.asked[k - 1]
            for step in range(1, FPS // 2 + 1):
                t = ease(step / (FPS // 2))
                centre = tuple(b + (c - b) * t for b, c in zip(before, cell, strict=True))
                yield frame(env, tint, centre, CLOSE, (title, label), filled=filled)
        hold = FPS if cells <= 4 else FPS // 4
        yield from [frame(env, tint, cell, CLOSE, (title, label), filled=filled)] * hold
        good = sent[k] == env.answers[k]
        filled[cell], right = (sent[k], good), right + good
        note = f"{label}: {sent[k]} " + (
            "is right" if good else f"is wrong ({env.answers[k]})"
        )
        shot = frame(
            env, tint, cell, CLOSE, (title, note), GREEN if good else RED, filled
        )
        yield from [shot] * (FPS * 3 // 2 if cells <= 4 else FPS * 3 // 4)
    for step in range(1, FPS + 1):
        t = ease(step / FPS)
        scale = CLOSE * (FULL / CLOSE) ** t
        centre = tuple(c + (w - c) * t**3 for w, c in zip(whole, last, strict=True))
        yield frame(
            env, tint, centre, scale, (title, note), GREEN if good else RED, filled
        )
    end = (title, f"{right} of {cells} cells right")
    yield from [
        frame(env, tint, whole, FULL, end, GREEN if right == cells else RED)
    ] * (2 * FPS)


def film(row, name, path):
    size = (WIDTH, HEIGHT + BAR)
    return encode(
        (np.asarray(p).tobytes() for p in pictures(row, name)), path, size, FPS
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument(
        "runs", type=Path, help="a model's .jsonl from worlds.bench.extra"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", help="label for the model; its id by default")
    args = parser.parse_args()
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "sudoku1000" and isinstance(row.get("numbers"), list):
            clip = args.output / f"{row['variant'].split()[0]}-{row['seed']}.mp4"
            print(film(row, args.name or row["model"], clip))


if __name__ == "__main__":
    main()
