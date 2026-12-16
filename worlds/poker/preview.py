"""Generate an animated preview GIF showing masked showdown prediction and reveal."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from worlds.fonts import typeface

from . import PokerShowdown

SCALE_W, SCALE_H = 720, 405


def _banner(frame: Image.Image, text: str) -> Image.Image:
    out = frame.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    box = (w // 2 - 220, h // 2 - 24, w // 2 + 220, h // 2 + 24)
    draw.rounded_rectangle(
        box, radius=10, fill=(14, 18, 26), outline=(239, 188, 92), width=2
    )
    draw.text(
        (w // 2, h // 2),
        text,
        font=typeface("DejaVuSans-Bold.ttf", 18),
        fill=(239, 188, 92),
        anchor="mm",
    )
    return out


def build_preview(output: Path) -> Path:
    env = PokerShowdown()
    frames: list[Image.Image] = []
    durations: list[int] = []

    showcase = [
        ("triton-river-checkraise", 0),
        ("hcl-missed-flush-triple", 1),
    ]
    for hand_id, guess in showcase:
        masked_arr, info = env.reset(seed=0, options={"hand": hand_id})
        masked = Image.fromarray(masked_arr).resize(
            (SCALE_W, SCALE_H), Image.Resampling.LANCZOS
        )
        pick_name = info["players"][guess]["name"]
        locked = _banner(masked, f"PREDICTION LOCKED: {pick_name}")

        revealed_arr, _, _, _, _ = env.step(guess)
        revealed = Image.fromarray(revealed_arr).resize(
            (SCALE_W, SCALE_H), Image.Resampling.LANCZOS
        )

        frames.extend([masked, locked, revealed])
        durations.extend([2200, 1100, 2600])

    quantized = [f.quantize(colors=96, dither=Image.Dither.NONE) for f in frames]
    quantized[0].save(
        output,
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("preview.gif")
    )
    args = parser.parse_args()
    out = build_preview(args.output)
    print(f"{out}: {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
