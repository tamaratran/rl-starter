"""Extract and mask hole-card overlays from real poker stream broadcast videos.

Given a broadcast video file and a JSON manifest of hand timestamps + RFID card
bounding boxes, this module extracts the pre-reveal showdown frame, redacts or
blurs all hole-card and win-equity graphics, extracts the post-reveal frame, and
writes a dataset directory consumable by ``gym.make("Whim/PokerShowdown-v0", dataset=...)``.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from worlds.fonts import typeface

Box = tuple[int, int, int, int]


def mask_frame(
    image: Image.Image,
    boxes: list[Box] | list[list[int]],
    *,
    mode: str = "redact",
    label: str = "HIDDEN",
) -> Image.Image:
    """Mask hole-card and win-probability HUD regions on a poker broadcast frame.

    In ``redact`` mode (default), each bounding box is completely overwritten with
    opaque broadcast slate so zero original card pixels remain.
    """
    if mode not in {"redact", "blur"}:
        raise ValueError(f"Unsupported mask mode: {mode!r}")
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    width, height = out.size

    for raw in boxes:
        x1, y1, x2, y2 = (int(v) for v in raw)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        if mode == "blur":
            region = out.crop((x1, y1, x2, y2)).filter(
                ImageFilter.GaussianBlur(radius=24)
            )
            darkened = Image.blend(
                region, Image.new("RGB", region.size, (18, 22, 30)), 0.55
            )
            out.paste(darkened, (x1, y1))
            draw.rectangle((x1, y1, x2, y2), outline=(239, 188, 92), width=2)
        else:
            draw.rectangle(
                (x1, y1, x2, y2), fill=(24, 29, 40), outline=(239, 188, 92), width=2
            )
        if label and (x2 - x1) >= 48 and (y2 - y1) >= 20:
            font_size = max(10, min(18, (y2 - y1) // 3))
            draw.text(
                ((x1 + x2) // 2, (y1 + y2) // 2),
                label,
                font=typeface("DejaVuSans-Bold.ttf", font_size),
                fill=(239, 188, 92),
                anchor="mm",
            )
    return out


def _ffmpeg_bin() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg is required to extract frames from broadcast video"
        ) from exc


def extract_frame(video_path: str | Path, timestamp: float) -> Image.Image:
    """Extract a single RGB frame at ``timestamp`` seconds from a broadcast video."""
    video = Path(video_path)
    if not video.exists():
        raise FileNotFoundError(f"Broadcast video not found: {video}")
    ffmpeg = _ffmpeg_bin()
    with tempfile.TemporaryDirectory() as tmp:
        out_png = Path(tmp) / "frame.png"
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{timestamp:.3f}",
                "-i",
                str(video),
                "-frames:v",
                "1",
                str(out_png),
            ],
            check=True,
        )
        return Image.open(out_png).convert("RGB")


def build_dataset(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    mode: str = "redact",
) -> Path:
    """Build a masked poker showdown dataset from a broadcast video manifest.

    Manifest format::

        {
          "hands": [
            {
              "id": "hand-01",
              "title": "River overbet showdown",
              "event": "Hustler Casino Live",
              "video": "stream.mp4",
              "showdown_time": 124.5,
              "reveal_time": 131.0,
              "card_masks": [[40, 420, 210, 520], [750, 420, 920, 520]],
              "players": [{"name": "Player A"}, {"name": "Player B"}],
              "winner": 0
            }
          ]
        }
    """
    manifest_file = Path(manifest_path)
    base_dir = manifest_file.parent
    raw = json.loads(manifest_file.read_text())

    out = Path(output_dir)
    (out / "masked").mkdir(parents=True, exist_ok=True)
    (out / "revealed").mkdir(parents=True, exist_ok=True)

    hands_out = []
    for item in raw["hands"]:
        hand_id = item["id"]
        if "source_image" in item:
            pre_frame = Image.open(base_dir / item["source_image"]).convert("RGB")
            post_frame = (
                Image.open(base_dir / item["reveal_image"]).convert("RGB")
                if "reveal_image" in item
                else pre_frame.copy()
            )
        else:
            video = base_dir / item["video"]
            pre_frame = extract_frame(video, float(item["showdown_time"]))
            post_frame = extract_frame(video, float(item["reveal_time"]))

        masked = mask_frame(pre_frame, item.get("card_masks", []), mode=mode)
        masked_rel = f"masked/{hand_id}.png"
        revealed_rel = f"revealed/{hand_id}.png"
        masked.save(out / masked_rel)
        post_frame.save(out / revealed_rel)

        entry = {
            k: v
            for k, v in item.items()
            if k not in {"video", "source_image", "reveal_image", "card_masks"}
        }
        entry["masked_image"] = masked_rel
        entry["revealed_image"] = revealed_rel
        hands_out.append(entry)

    (out / "hands.json").write_text(json.dumps({"hands": hands_out}, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Path to broadcast manifest JSON")
    parser.add_argument("output", type=Path, help="Destination dataset directory")
    parser.add_argument("--mode", choices=("redact", "blur"), default="redact")
    args = parser.parse_args()
    out = build_dataset(args.manifest, args.output, mode=args.mode)
    print(f"Wrote masked poker dataset to {out}")


if __name__ == "__main__":
    main()
