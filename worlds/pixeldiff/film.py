"""Film a PixelDiff episode step by step, showing target vs render and pixel-diff overlay.

python -m worlds.pixeldiff.film out.mp4 --seed 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans, typeface

from . import LIMIT, MATCH_THRESHOLD, PixelDiff, pixel_metrics, solve
from .scenes import PANEL_SIZE

SIZE = (960, 600)
FPS = 2


def mono(size: int):
    return typeface("DejaVuSansMono.ttf", size)


def diff_highlight(target: Image.Image, current: Image.Image) -> Image.Image:
    """Blend a crisp crimson outline tint onto mismatched pixels."""
    a = np.asarray(target, dtype=np.int16)
    b = np.asarray(current, dtype=np.int16)
    bad = np.max(np.abs(a - b), axis=2) > 2
    out = b.copy()
    out[bad, 0] = np.clip((out[bad, 0] * 0.45 + 239 * 0.55), 0, 255)
    out[bad, 1] = np.clip((out[bad, 1] * 0.45 + 68 * 0.55), 0, 255)
    out[bad, 2] = np.clip((out[bad, 2] * 0.45 + 68 * 0.55), 0, 255)
    return Image.fromarray(out.astype(np.uint8), mode="RGB")


def frame_for(
    target: Image.Image,
    current: Image.Image,
    title: str,
    name: str,
    patch_text: str,
    match: float,
    bugs_left: int,
    step: int,
    total: int,
    show_diff: bool = True,
) -> Image.Image:
    w, h = SIZE
    pw, ph = PANEL_SIZE
    canvas = Image.new("RGB", SIZE, "#141518")
    draw = ImageDraw.Draw(canvas)

    draw.rectangle((0, 0, w, 50), fill="#0f1013")
    draw.line((0, 50, w, 50), fill="#2d3038", width=1)
    draw.text(
        (20, 25),
        f"PIXELDIFF · {title.upper()}",
        font=sans(17, True),
        fill="#f4f3ee",
        anchor="lm",
    )
    draw.text((w - 20, 25), name, font=sans(16, True), fill="#f4f3ee", anchor="rm")

    left_x, right_x, panel_y = 20, w - 20 - pw, 80
    draw.text(
        (left_x, 65), "TARGET MOCKUP", font=sans(12, True), fill="#989ca6", anchor="lm"
    )
    right_label = (
        "CURRENT RENDER (100% MATCH)"
        if match >= MATCH_THRESHOLD
        else f"CURRENT RENDER  ·  {match * 100:.1f}% MATCH ({bugs_left} BUGS LEFT)"
    )
    draw.text(
        (right_x, 65),
        right_label,
        font=sans(12, True),
        fill="#6ee7b7" if match >= MATCH_THRESHOLD else "#f59e0b",
        anchor="lm",
    )

    shown_right = (
        diff_highlight(target, current)
        if (show_diff and match < MATCH_THRESHOLD)
        else current
    )
    canvas.paste(target, (left_x, panel_y))
    canvas.paste(shown_right, (right_x, panel_y))
    draw.rectangle(
        (left_x - 1, panel_y - 1, left_x + pw, panel_y + ph), outline="#2d3038", width=1
    )
    draw.rectangle(
        (right_x - 1, panel_y - 1, right_x + pw, panel_y + ph),
        outline="#2d3038",
        width=1,
    )

    bar_y = panel_y + ph + 14
    draw.rectangle((0, bar_y, w, h), fill="#0f1013")
    draw.line((0, bar_y, w, bar_y), fill="#2d3038", width=1)
    draw.text(
        (20, bar_y + 22),
        f"PATCH {step}/{total}"
        if step > 0
        else "INITIAL BROKEN CSS (RED = PIXEL DIFF)",
        font=sans(12, True),
        fill="#6ee7b7" if match >= MATCH_THRESHOLD else "#989ca6",
        anchor="lm",
    )
    draw.text(
        (20, bar_y + 52),
        patch_text if len(patch_text) <= 92 else patch_text[:91] + "…",
        font=mono(13),
        fill="#6ee7b7" if match >= MATCH_THRESHOLD else "#f4f3ee",
        anchor="lm",
    )
    return canvas


def pictures(seed: int = 0, patches: list[str] | None = None, name: str = "Reference"):
    env = PixelDiff()
    _, info = env.reset(seed=seed)
    steps = patches if patches is not None else solve(env)
    total = len(steps)

    initial_bugs = env._bugs_remaining()
    f0 = frame_for(
        env.target_img,
        env.current_img,
        info["title"],
        name,
        f"{initial_bugs} CSS layout & polish bugs planted ({LIMIT} tries max)",
        info["pixel_match"],
        initial_bugs,
        0,
        total,
        show_diff=False,
    )
    yield from [f0] * (2 * FPS)
    f0_diff = frame_for(
        env.target_img,
        env.current_img,
        info["title"],
        name,
        f"{initial_bugs} CSS layout & polish bugs planted ({LIMIT} tries max)",
        info["pixel_match"],
        initial_bugs,
        0,
        total,
        show_diff=True,
    )
    yield from [f0_diff] * (2 * FPS)

    for idx, patch in enumerate(steps, 1):
        _, _, ended, truncated, info = env.step(patch)
        f = frame_for(
            env.target_img,
            env.current_img,
            info["title"],
            name,
            patch.replace("\n", "  "),
            info["pixel_match"],
            env._bugs_remaining(),
            idx,
            total,
            show_diff=not info["success"],
        )
        yield from [f] * (2 * FPS)
        if ended or truncated:
            break

    match, _ = pixel_metrics(env.target_img, env.current_img)
    final = frame_for(
        env.target_img,
        env.current_img,
        info["title"],
        name,
        "Pixel match!" if match >= MATCH_THRESHOLD else info["reason"],
        match,
        env._bugs_remaining(),
        info["steps"],
        total,
        show_diff=False,
    )
    yield from [final] * (3 * FPS)


def film(
    path: Path, seed: int = 0, patches: list[str] | None = None, name: str = "Reference"
) -> Path:
    return encode(
        (np.asarray(p).tobytes() for p in pictures(seed, patches, name)),
        path,
        SIZE,
        FPS,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("output", type=Path, help="output .mp4 path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="Reference")
    args = parser.parse_args()
    print(film(args.output, seed=args.seed, name=args.name))


if __name__ == "__main__":
    main()
