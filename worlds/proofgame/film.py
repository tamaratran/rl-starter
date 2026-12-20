"""Film a saved game move by move beside the position it had to reach.

python -m worlds.proofgame.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.proofgame.film --preview worlds/proofgame/preview.gif
"""

import argparse
import json
from pathlib import Path

import chess
import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans, serif

from . import HEIGHT, INK, PAPER, VARIANTS, WIDTH, ProofGame, draw

WON, LOST = "#1f6b3a", "#9c2f1f"

FPS = 2
BAR = 216  # the written game and the verdict, large enough to read in a small player
SIZE = (2 * WIDTH, HEIGHT + BAR)


def pictures(row, name):
    """The target on the left; on the right the submitted game, one move at a time."""
    env = ProofGame(**VARIANTS[row["variant"]])
    target, _ = env.reset(seed=row["seed"])
    verdict = env.step(row["moves"])[4]
    if float(verdict["success"]) != row["score"]:
        raise ValueError(
            f"The game regraded as {verdict['success']}, saved as {row['score']}"
        )
    board, played = chess.Board(), []

    def shot(caption, note, color=INK):
        image = Image.new("RGB", SIZE, PAPER)
        image.paste(Image.fromarray(target), (0, 0))
        page = draw(board, caption, title=f"{name}'s solution")
        image.paste(Image.fromarray(page), (WIDTH, 0))
        d = ImageDraw.Draw(image)
        d.line((WIDTH, 24, WIDTH, HEIGHT - 24), fill=(190, 184, 170))
        d.line((34, HEIGHT, 2 * WIDTH - 34, HEIGHT), fill=INK)
        room = 2 * WIDTH - 108 - d.textlength(note, font=sans(40, True))
        size = 40  # a long label shrinks rather than run into the verdict
        while size > 12 and d.textlength(name, font=sans(size, True)) > room:
            size -= 2
        d.text((34, HEIGHT + 40), name, font=sans(size, True), fill=INK, anchor="lm")
        d.text(
            (2 * WIDTH - 34, HEIGHT + 40),
            note,
            font=sans(40, True),
            fill=color,
            anchor="rm",
        )
        pairs = [
            f"{k // 2 + 1}. " + " ".join(played[k : k + 2])
            for k in range(0, len(played), 2)
        ]
        for line in range(0, len(pairs), 3):
            d.text(
                (34, HEIGHT + 106 + 62 * (line // 3)),
                "    ".join(pairs[line : line + 3]),
                font=serif(52),
                fill=INK,
                anchor="lm",
            )
        return image

    yield from [shot("Starting position", "Find the game")] * (2 * FPS)
    for count, move in enumerate(verdict["played"], 1):
        board.push_uci(move)
        played.append(move)
        side = "White" if count % 2 else "Black"
        yield from [shot(f"{side} played {move}", f"Move {count} of {env.plies}")] * 2
    end = verdict["reason"].capitalize()
    color = WON if verdict["success"] else LOST
    yield from [shot("End of the game", end, color)] * (4 * FPS)


def film(row, name, path):
    return encode(
        (np.asarray(p).tobytes() for p in pictures(row, name)), path, SIZE, FPS
    )


def preview(path, seed=0, variant="5moves"):
    """The game the position was made from, as a small GIF."""
    env = ProofGame(**VARIANTS[variant])
    env.reset(seed=seed)
    row = {"seed": seed, "variant": variant, "moves": " ".join(env.game), "score": 1.0}
    shots = [
        p.resize((720, 544), Image.Resampling.LANCZOS).quantize(64)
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
        "--preview", type=Path, help="write the reference game here instead"
    )
    args = parser.parse_args()
    if args.preview:
        return print(preview(args.preview))
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "proofgame" and "moves" in row:
            path = args.output / f"{row['variant']}-{row['seed']}.mp4"
            print(film(row, args.name or row["model"], path))


if __name__ == "__main__":
    main()
