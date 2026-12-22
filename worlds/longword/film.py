"""Film saved rounds: the keyboard, the model's word typed key by key, then the verdict.

python -m worlds.longword.film evals/codex/command-codex-gpt-6.3-astra.jsonl out.mp4 --name "GPT-6.3 Astra"
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans

from . import KEY, LEFT, ROWS, Longword, replay

FPS = 20
WIDTH, HEIGHT, BAR = 960, 560, 40
GREEN, RED, INK, PAPER = "#2e9e5b", "#d64545", "#1f1f1f", "#f4f1ea"


def boxes(keys):
    """Where each letter's key is in the environment's picture."""
    found, start = {}, 0
    for row, count in enumerate(ROWS):
        for col in range(count):
            x, y = 70 + row * 50 + col * (KEY + 8), 40 + row * (KEY + 8)
            found[keys[start + col]] = (x, y, x + KEY, y + KEY, col < LEFT[row])
        start += count
    return found


def page(board, typed, colors, note, color, title):
    image = Image.new("RGB", (WIDTH, HEIGHT + BAR), PAPER)
    small = board.resize((WIDTH, round(board.height * WIDTH / board.width)))
    image.paste(small)
    d = ImageDraw.Draw(image)
    size = min(64, int((WIDTH - 80) / max(len(typed), 1) / 0.8))
    wide = size * 0.8
    left = WIDTH / 2 - wide * len(typed) / 2
    for k, letter in enumerate(typed):
        at = (left + wide * (k + 0.5), small.height + 70)
        d.text(at, letter.upper(), colors[k], sans(size, True), anchor="mm")
    d.text((WIDTH / 2, small.height + 150), note, color, sans(26, True), anchor="mm")
    d.rectangle((0, HEIGHT, WIDTH, HEIGHT + BAR), fill="#171819")
    d.text((16, HEIGHT + BAR / 2), title, "#e8e9ee", sans(17, True), anchor="lm")
    return image


def pictures(row, name):
    env = Longword(rule=row["variant"])
    picture, _ = env.reset(seed=row["seed"])
    word = row.get("word") if isinstance(row.get("word"), str) else ""
    score, verdict = replay(row["seed"], row["variant"], word)
    if score != row["score"]:
        raise ValueError(f"The round regraded as {score}")
    word = verdict["word"]
    board, where = Image.fromarray(picture), boxes(env.keys)
    title = f"{name}  ·  longest word, {row['variant']}"
    yield from [page(board, "", [], "", INK, title)] * FPS
    left = {letter for letter, box in where.items() if box[4]}
    allowed = {
        "left hand": left,
        "right hand": set(where) - left,
        "top row": set(env.keys[: ROWS[0]]),
    }.get(row["variant"])
    colors = []
    for k, letter in enumerate(word):
        if allowed is not None:
            good = letter in allowed
        else:
            good = k == 0 or (letter in left) != (word[k - 1] in left)
        colors.append(GREEN if good and letter in where else RED)
        lit = board.copy()
        if letter in where:
            box = where[letter][:4]
            ImageDraw.Draw(lit).rounded_rectangle(box, 14, None, colors[-1], 9)
        yield from [page(lit, word[: k + 1], colors, "", INK, title)] * (FPS // 5)
    best = verdict["longest"][0]
    if score:
        note, color = f"{len(word)} letters: a longest word", GREEN
    elif "longest has" in verdict["reason"]:
        note = f"{len(word)} letters. The longest is {best} ({len(best)})"
        color = RED
    else:
        note, color = f"{verdict['reason']}. The longest is {best}", RED
    yield from [page(board, word, colors, note, color, title)] * (FPS * 5 // 2)


def film(rows, name, path):
    size = (WIDTH, HEIGHT + BAR)
    shots = (np.asarray(p).tobytes() for row in rows for p in pictures(row, name))
    return encode(shots, path, size, FPS)


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("runs", type=Path, help="a model's .jsonl")
    parser.add_argument("output", type=Path, help="the .mp4 to write")
    parser.add_argument("--name", help="label for the model; its id by default")
    parser.add_argument("--seed", type=int, default=1, help="which keyboard to show")
    args = parser.parse_args()
    rows = map(json.loads, args.runs.read_text().splitlines())
    rows = [
        row
        for row in rows
        if row["environment"] == "longword" and row["seed"] == args.seed
    ]
    if not rows:
        raise SystemExit("No saved rounds match")
    print(film(rows, args.name or rows[0]["model"], args.output))


if __name__ == "__main__":
    main()
