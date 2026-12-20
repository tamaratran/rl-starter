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
from worlds.fonts import sans
from worlds.headless.views import AMBER, INK

from . import HEIGHT, VARIANTS, WIDTH, ProofGame, draw

FPS = 2
BAR = 60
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
    board = chess.Board()

    def shot(caption, note, color=INK):
        image = Image.new("RGB", SIZE, "#171819")
        image.paste(Image.fromarray(target), (0, 0))
        image.paste(Image.fromarray(draw(board, caption)), (WIDTH, 0))
        d = ImageDraw.Draw(image)
        d.text(
            (16, HEIGHT + BAR // 2), name, font=sans(18, True), fill=INK, anchor="lm"
        )
        d.text(
            (2 * WIDTH - 16, HEIGHT + BAR // 2),
            note,
            font=sans(18, True),
            fill=color,
            anchor="rm",
        )
        return image

    yield from [shot("The model's game  ·  start", "Find the game")] * (2 * FPS)
    for count, move in enumerate(verdict["played"], 1):
        board.push_uci(move)
        side = "White" if count % 2 else "Black"
        yield from [
            shot(
                f"The model's game  ·  {(count + 1) // 2}. {side} {move}",
                f"Move {count} of {env.plies}",
            )
        ] * 2
    end = verdict["reason"].capitalize()
    color = "#a7dbb5" if verdict["success"] else AMBER
    yield from [shot("The model's game  ·  end", end, color)] * (4 * FPS)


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
        p.resize((720, 424), Image.Resampling.LANCZOS).quantize(64)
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
