"""Generate preview.gif from real masked and revealed poker broadcast hands."""

from pathlib import Path

from PIL import Image

from .hands import HANDS
from .render import render_hand


def generate_preview(out_path: Path | None = None) -> Path:
    dest = out_path or (Path(__file__).parent / "preview.gif")
    frames: list[Image.Image] = []
    durations: list[int] = []

    for hand in HANDS:
        masked = Image.fromarray(render_hand(hand, reveal=False)).resize(
            (640, 360), Image.Resampling.LANCZOS
        )
        revealed = Image.fromarray(
            render_hand(hand, reveal=True, predicted=hand.winner)
        ).resize((640, 360), Image.Resampling.LANCZOS)
        frames.extend([masked, revealed])
        durations.extend([1800, 1800])

    frames[0].save(
        dest,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return dest


if __name__ == "__main__":
    path = generate_preview()
    print(f"Wrote {path} ({path.stat().st_size // 1024} KB)")
