"""Film a saved spacewalk move by move and check it grades as it was recorded.

python -m worlds.spacewalk3d.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.spacewalk3d.film --preview worlds/spacewalk3d/preview.gif
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans
from worlds.headless.views import AMBER, INK

from . import HEIGHT, MOVES, WIDTH, Spacewalk3D, solve

FPS = 6
BAR = 56
SIZE = (WIDTH, HEIGHT + BAR)
INSET = (300, 200)
# Top corners the status text and the helmet inset cover: side, then the free share of the half width and half height.
COVERED = ((-1, 0.36, 0.7), (1, 0.3, 0.27))


def pictures(row, name):
    """Every move of a walk. Drawn in the site's scene, the station is seen from outside with the
    route so far, the helmet view the model had in the corner; otherwise the helmet view alone."""
    from worlds import walkthrough

    env = Spacewalk3D(**row.get("size", {}))
    frame, info = env.reset(seed=row["seed"])
    faults = max(1, len(env.state().get("faults", (0,))))
    trail, back = [np.array(env.state()["at"], float)], None

    def shot(note, color=INK):
        nonlocal back
        image = Image.new("RGB", SIZE, "#171819")
        d = ImageDraw.Draw(image)
        if walkthrough.enabled:
            from . import scene, walk

            state = env.state()
            boxes = scene.STATIONS[state.get("station", "small")][0]
            corners = [
                (x, y, z)
                for lo, hi, _ in boxes
                for x in (lo[0], hi[0])
                for y in (lo[1], hi[1])
                for z in (lo[2], hi[2])
            ]
            need = walk.distance([*corners, *trail], (WIDTH, HEIGHT), trail, COVERED)
            # Pull back at once so the astronaut never leaves the picture; close in slowly.
            back = need if back is None else max(need, back + 0.2 * (need - back))
            image.paste(walk.outside(state, trail, back, (WIDTH, HEIGHT)), (0, 0))
            small = Image.fromarray(frame).resize(INSET, Image.LANCZOS)
            corner = (WIDTH - INSET[0] - 14, 14)
            image.paste(small, corner)
            d.rectangle(
                (
                    corner[0] - 2,
                    corner[1] - 2,
                    corner[0] + INSET[0] + 1,
                    corner[1] + INSET[1] + 1,
                ),
                outline="#d9dde3",
                width=2,
            )
            d.rectangle(
                (
                    corner[0] - 2,
                    corner[1] + INSET[1],
                    corner[0] + INSET[0] + 1,
                    corner[1] + INSET[1] + 26,
                ),
                fill="#171819",
            )
            d.text(
                (corner[0] + 8, corner[1] + INSET[1] + 13),
                "What the model sees",
                font=sans(14, True),
                fill="#d9dde3",
                anchor="lm",
            )
            d.rectangle((0, 0, 290, 88), fill="#171819")
            left = faults - len(state.get("faults", () if state["repaired"] else (0,)))
            share = round(100 * env.oxygen / env.air)
            d.text(
                (18, 30),
                f"Oxygen {share}%",
                font=sans(26, True),
                fill=AMBER if share < 20 else INK,
                anchor="lm",
            )
            d.text(
                (18, 64),
                f"{left} of {faults} repaired"
                if faults > 1
                else ("Repaired" if left else "Not repaired"),
                font=sans(26, True),
                fill="#a7dbb5" if left == faults else INK,
                anchor="lm",
            )
        else:
            image.paste(Image.fromarray(frame), (0, 0))
        d.text((16, HEIGHT + 28), name, font=sans(17, True), fill=INK, anchor="lm")
        d.text(
            (WIDTH - 16, HEIGHT + 28),
            note,
            font=sans(17, True),
            fill=color,
            anchor="rm",
        )
        return image

    yield from [shot("Start")] * FPS
    for count, move in enumerate(row["actions"], 1):
        if env.reason != "on the walk":
            break
        frame, _, _, _, info = env.step(
            MOVES.index(move) if isinstance(move, str) else move
        )
        trail.append(np.array(env.state()["at"], float))
        yield shot(
            f"Move {count}: {MOVES[move] if not isinstance(move, str) else move}"
        )
    if float(info["success"]) != row["score"]:
        raise ValueError(
            f"The walk regraded as {info['success']}, saved as {row['score']}"
        )
    end = shot(row["reason"].capitalize(), "#a7dbb5" if info["success"] else AMBER)
    yield from [end] * (2 * FPS)


def film(row, name, path):
    return encode(
        (np.asarray(p).tobytes() for p in pictures(row, name)), path, SIZE, FPS
    )


def preview(path, seed=0):
    """The reference astronaut, who knows where the panel is, as a small GIF."""
    env = Spacewalk3D()
    env.reset(seed=seed)
    row = {"seed": seed, "actions": solve(env), "score": 1.0, "reason": "back inside"}
    shots = [p.resize((480, 348)).quantize(48) for p in pictures(row, "Reference")][::2]
    shots[0].save(path, save_all=True, append_images=shots[1:], duration=200, loop=0)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument(
        "runs", type=Path, nargs="?", help="a model's .jsonl from worlds.bench.extra"
    )
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--name", help="label for the model; its id by default")
    parser.add_argument(
        "--preview", type=Path, help="write the reference walk here instead"
    )
    args = parser.parse_args()
    if args.preview:
        return print(preview(args.preview))
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "spacewalk3d" and "actions" in row:
            # The larger station's walks share seeds with the small one's.
            stem = f"{row['seed']}-large" if row.get("size") else f"{row['seed']}"
            print(film(row, args.name or row["model"], args.output / f"{stem}.mp4"))


if __name__ == "__main__":
    main()
