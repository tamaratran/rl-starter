"""Render a replay video of a Phish triage run."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans, typeface

from . import Phish, solve
from .render import HEIGHT as CLIENT_H
from .render import WIDTH

VIDEO_H = CLIENT_H + 60
BG = (15, 17, 23)
BAR_BG = (17, 24, 39)
INK = (241, 245, 249)
MUTED = (148, 163, 184)
GREEN = (74, 222, 128)
RED = (248, 113, 113)
AMBER = (251, 191, 36)


def _mono(size: int):
    return typeface("DejaVuSansMono.ttf", size)


def _compose(
    obs_arr, action_text: str, name: str, footer_note: str, accent=AMBER
) -> Image.Image:
    frame = Image.new("RGB", (WIDTH, VIDEO_H), BG)
    client = Image.fromarray(obs_arr)
    frame.paste(client, (0, 0))
    draw = ImageDraw.Draw(frame)

    draw.rectangle([0, CLIENT_H, WIDTH, VIDEO_H], fill=BAR_BG)
    draw.line([0, CLIENT_H, WIDTH, CLIENT_H], fill=(51, 65, 85), width=1)
    draw.text((18, CLIENT_H + 10), f"$ {action_text}", fill=accent, font=_mono(13))
    draw.text((18, CLIENT_H + 34), footer_note, fill=MUTED, font=sans(12))
    nw = draw.textlength(name, font=sans(13, bold=True))
    draw.text(
        (WIDTH - nw - 18, CLIENT_H + 20), name, fill=INK, font=sans(13, bold=True)
    )
    return frame


def pictures(seed: int = 0, actions: list[str] | None = None, name: str = "Reference"):
    """Yield PIL frames for a Phish triage replay."""
    env = Phish()
    obs, info = env.reset(seed=seed)
    seq = actions if actions is not None else solve(env)

    # Opening hold
    intro = _compose(
        obs,
        "inbox opened",
        name,
        f"{info['company']} (@{info['domain']}) — {info['total']} emails, {info['inspections_left']} inspections",
        accent=INK,
    )
    for _ in range(10):
        yield intro

    last_frame = intro
    for act in seq:
        obs, _reward, ended, truncated, info = env.step(act)
        mail = env.emails[env.selected - 1]
        if act.startswith("inspect"):
            note = f"Inspecting #{mail.index}: {mail.subject[:62]}"
            col = AMBER
            hold = 6
        elif act.startswith("quarantine"):
            note = f"Quarantined #{mail.index} — {mail.tell[:74]}"
            col = RED
            hold = 5
        elif act.startswith("approve"):
            note = f"Approved #{mail.index} — {mail.tell[:74]}"
            col = GREEN
            hold = 5
        elif ended or truncated:
            ok = info.get("success", False)
            note = (
                f"VERDICT: {info['correct']}/{info['total']} accurate · "
                f"Precision {info['precision'] * 100:.0f}% · Recall {info['recall'] * 100:.0f}%"
            )
            col = GREEN if ok else RED
            hold = 18
        else:
            note = info.get("reason", act)
            col = INK
            hold = 4

        last_frame = _compose(obs, act, name, note, accent=col)
        for _ in range(hold):
            yield last_frame
        if ended or truncated:
            break


def film(
    path: Path, seed: int = 0, actions: list[str] | None = None, name: str = "Reference"
) -> Path:
    path = Path(path)
    frames = [f.tobytes() for f in pictures(seed=seed, actions=actions, name=name)]
    encode(frames, path, (WIDTH, VIDEO_H), fps=6)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a Phish triage replay MP4")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", type=str, default="Reference")
    args = parser.parse_args()
    out = film(args.output, seed=args.seed, name=args.name)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
