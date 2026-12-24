"""Run the real-video Bags page: frames of two real handbags side by side, say which is fake.

    python -m worlds.bench.bagsreal FRAMES "command:python -m worlds.bench.codex gpt-6.3-astra"

FRAMES holds one folder of numbered JPEGs per pair: 2 frames per second of a reseller's "can
you spot the fake" clip, cut to the close-ups with the two bags side by side and the captions,
labels and presenter cropped away. The footage is not in this repository. The labels are the
seller's own answer in a follow-up video. Each pair is asked twice, as filmed and with the two
halves of every frame swapped, so always naming one side gets half.
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from PIL import Image

from worlds.bench.models import ask
from worlds.bench.site import model_slug

OUT = Path("evals/bagsreal")
SOURCE = "https://www.tiktok.com/@foreignobjects/video/"
# pair: (the side the fake is on as filmed, the clip it was cut from)
PAIRS = {
    "speedy-sep": ("left", "7683269466376916255"),
    "marmont": ("right", "7691057724611628319"),
    "lady-dior": ("right", "7696581269672561951"),
    "medallion": ("right", "7698524711604587806"),
    "kelly": ("left", "7707453632496651551"),
    "speedy-dec": ("right", "7715228268152081678"),
}
OTHER = {"left": "right", "right": "left"}


def swap(picture):
    half = picture.width // 2
    out = Image.new("RGB", picture.size)
    out.paste(picture.crop((half, 0, picture.width, picture.height)), (0, 0))
    out.paste(picture.crop((0, 0, half, picture.height)), (picture.width - half, 0))
    return out


def attempt(frames, model, pair, swapped):
    paths = sorted(
        (frames / pair).glob("*.jpg"), key=lambda p: int(re.sub(r"\D", "", p.stem))
    )
    if not paths:
        raise SystemExit(f"no frames for {pair} in {frames}")
    pictures = [Image.open(path).convert("RGB") for path in paths]
    fake = PAIRS[pair][0]
    if swapped:
        pictures, fake = [swap(p) for p in pictures], OTHER[fake]
    for picture in pictures:
        picture.info["lossy"] = True  # sent as JPEG, like the frames on disk
    schema = {
        "type": "object",
        "properties": {"fake": {"type": "string", "enum": ["left", "right"]}},
        "required": ["fake"],
        "additionalProperties": False,
    }
    prompt = (
        f"These {len(pictures)} pictures are frames, in order, 2 per second, from a muted "
        "video by a handbag reseller. Every frame shows two handbags of the same model side "
        "by side: the left half is always one bag and the right half is always the other, "
        "in matching close-ups. One bag is genuine and the other is a counterfeit. "
        "Call submit_plan with `fake`: `left` or `right`, the side the counterfeit is on."
    )
    row = {"model": model, "environment": "bagsreal", "variant": pair, "seed": swapped}
    reply = ask(model, prompt, pictures, schema, str(OUT / "replies"))
    said = (reply["proposal"] or {}).get("fake")
    return row | {
        "score": float(said == fake),
        "reason": f"the fake is on the {fake}",
        "answer": said,
        "fake": fake,
        "source": SOURCE + PAIRS[pair][1],
        "request_hash": reply["request_hash"],
    }


def main():
    frames = Path(sys.argv[1])
    for model in sys.argv[2:]:
        jobs = [(pair, swapped) for pair in PAIRS for swapped in (0, 1)]
        with ThreadPoolExecutor(3) as pool:
            rows = list(
                pool.map(partial(attempt, frames, model), *zip(*jobs, strict=True))
            )
        path = OUT / f"{model_slug(model)}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(model, sum(r["score"] for r in rows), "of", len(rows))


if __name__ == "__main__":
    main()
