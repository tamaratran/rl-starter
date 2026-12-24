"""Extract and mask hole-card overlays from real poker stream broadcast videos.

Given a broadcast video file and a JSON manifest of chronological hand windows
and RFID card bounding boxes, this module:

1. Cuts the pre-showdown video clip with hole-card and win-equity overlays
   redacted across every frame (and audio stripped so commentators cannot spoil
   hole cards), preserving players' faces, expressions, and body language.
2. Cuts the unmasked showdown reveal clip.
3. Builds an 8-frame masked keyframe storyboard (two per row, 1280x1440) showing the temporal
   progression of faces and betting action for Gymnasium observations and vision
   models, plus an unmasked showdown reveal frame.
4. Writes a dataset directory consumable by ``gym.make("Whim/PokerShowdown-v0", dataset=...)``.
"""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageOps

from worlds.fonts import typeface

Box = tuple[int, int, int, int]
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def _validate_hand_id(hand_id: str) -> str:
    if not isinstance(hand_id, str) or not SAFE_ID.fullmatch(hand_id):
        raise ValueError(
            f"Invalid hand id {hand_id!r}: use letters, digits, '_' or '-' only"
        )
    return hand_id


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
    applied = 0

    for raw in boxes:
        x1, y1, x2, y2 = (int(v) for v in raw)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        applied += 1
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
    if applied == 0:
        raise ValueError("At least one card_masks box must overlap the broadcast frame")
    return out


STORYBOARD_FRAMES = 8
STORYBOARD_FRACTIONS = (0.02, 0.16, 0.30, 0.44, 0.58, 0.72, 0.86, 0.98)


def build_storyboard(
    frames: list[Image.Image],
    *,
    labels: list[str] | None = None,
    tile: tuple[int, int] = (640, 360),
) -> Image.Image:
    """Compose chronological masked frames, two per row, into one storyboard image."""
    if not frames or len(frames) % 2:
        raise ValueError(
            f"Storyboard expects an even number of frames, got {len(frames)}"
        )
    tile_w, tile_h = tile
    rows = len(frames) // 2
    width, height = tile_w * 2, tile_h * rows
    canvas = Image.new("RGB", (width, height), (10, 14, 22))
    draw = ImageDraw.Draw(canvas)
    badge_font = typeface("DejaVuSans-Bold.ttf", 14)

    for idx, frame in enumerate(frames):
        col, row = idx % 2, idx // 2
        x0, y0 = col * tile_w, row * tile_h
        fitted = ImageOps.fit(frame.convert("RGB"), (tile_w, tile_h))
        canvas.paste(fitted, (x0, y0))
        if labels and idx < len(labels):
            text = labels[idx]
            bbox = draw.textbbox((0, 0), text, font=badge_font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.rounded_rectangle(
                (x0 + 8, y0 + 8, x0 + 20 + tw, y0 + 16 + th),
                radius=4,
                fill=(10, 14, 22),
                outline=(239, 188, 92),
                width=1,
            )
            draw.text(
                (x0 + 14, y0 + 11),
                text,
                font=badge_font,
                fill=(239, 188, 92),
            )

    draw.line([(tile_w, 0), (tile_w, height)], fill=(239, 188, 92), width=2)
    for row in range(1, rows):
        draw.line(
            [(0, row * tile_h), (width, row * tile_h)], fill=(239, 188, 92), width=2
        )
    return canvas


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


def mask_video(
    video_path: str | Path,
    start: float,
    end: float,
    boxes: list[Box] | list[list[int]],
    output_path: str | Path,
    *,
    width: int = 640,
    height: int = 360,
    crf: int = 28,
    strip_audio: bool = True,
) -> Path:
    """Cut ``[start, end]`` from ``video_path`` and redact ``boxes`` on every frame."""
    video = Path(video_path)
    if not video.exists():
        raise FileNotFoundError(f"Broadcast video not found: {video}")
    duration = float(end) - float(start)
    if duration <= 0:
        raise ValueError(f"Clip end ({end}) must be greater than start ({start})")
    if not boxes:
        raise ValueError("card_masks must be non-empty when masking video")

    filters = []
    for raw in boxes:
        x1, y1, x2, y2 = (int(v) for v in raw)
        if x2 <= x1 or y2 <= y1:
            continue
        w, h = x2 - x1, y2 - y1
        filters.append(f"drawbox=x={x1}:y={y1}:w={w}:h={h}:color=0x181d28@1.0:t=fill")
        filters.append(f"drawbox=x={x1}:y={y1}:w={w}:h={h}:color=0xefbc5c@1.0:t=2")
    if not filters:
        raise ValueError("At least one card_masks box must have positive area")
    filters.append(f"scale={width}:{height}:flags=lanczos")

    out = Path(output_path)
    cmd = [
        _ffmpeg_bin(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(video),
        "-t",
        f"{duration:.3f}",
        "-vf",
        ",".join(filters),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    if strip_audio:
        cmd.append("-an")
    else:
        cmd.extend(["-c:a", "aac", "-b:a", "64k"])
    cmd.append(str(out))
    subprocess.run(cmd, check=True)
    return out


def extract_clip(
    video_path: str | Path,
    start: float,
    end: float,
    output_path: str | Path,
    *,
    width: int = 640,
    height: int = 360,
    crf: int = 28,
    strip_audio: bool = False,
) -> Path:
    """Cut an unmasked showdown reveal clip ``[start, end]`` from ``video_path``."""
    video = Path(video_path)
    if not video.exists():
        raise FileNotFoundError(f"Broadcast video not found: {video}")
    duration = float(end) - float(start)
    if duration <= 0:
        raise ValueError(f"Clip end ({end}) must be greater than start ({start})")

    out = Path(output_path)
    cmd = [
        _ffmpeg_bin(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(video),
        "-t",
        f"{duration:.3f}",
        "-vf",
        f"scale={width}:{height}:flags=lanczos",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    if strip_audio:
        cmd.append("-an")
    else:
        cmd.extend(["-c:a", "aac", "-b:a", "64k"])
    cmd.append(str(out))
    subprocess.run(cmd, check=True)
    return out


def build_dataset(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    mode: str = "redact",
) -> Path:
    """Build a masked poker showdown dataset from a broadcast video manifest.

    Supports both multi-frame **video clip** manifests (``pre_start``,
    ``pre_end``, ``reveal_start``, ``reveal_end``) and single-frame manifests
    (``showdown_time`` / ``reveal_time`` or ``source_image``).
    """
    manifest_file = Path(manifest_path)
    base_dir = manifest_file.parent
    raw = json.loads(manifest_file.read_text())

    raw_hands = raw.get("hands")
    if not raw_hands:
        raise ValueError("Manifest must contain at least one hand")

    # Validate all manifest metadata upfront before touching disk.
    seen_ids: set[str] = set()
    validated: list[tuple[str, dict, list]] = []
    for item in raw_hands:
        hand_id = _validate_hand_id(item["id"])
        if hand_id in seen_ids:
            raise ValueError(f"Duplicate hand id in manifest: {hand_id!r}")
        seen_ids.add(hand_id)

        players = item.get("players")
        if not isinstance(players, list) or len(players) != 2:
            raise ValueError(f"Hand {hand_id!r} must have exactly 2 players")
        raw_winner = item.get("winner")
        if isinstance(raw_winner, bool) or raw_winner not in (0, 1):
            raise ValueError(
                f"Hand {hand_id!r}: winner must be 0 or 1, got {raw_winner!r}"
            )
        masks = item.get("card_masks")
        if not masks:
            raise ValueError(
                f"Hand {hand_id!r} must define non-empty card_masks to hide hole cards"
            )
        validated.append((hand_id, item, masks))

    out = Path(output_dir).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    # Stage assets one hand at a time on disk so memory stays O(1) and failures
    # never corrupt an existing output directory.
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}.tmp-") as tmp:
        stage = Path(tmp)
        (stage / "masked").mkdir()
        (stage / "revealed").mkdir()
        (stage / "clips").mkdir()
        hands_out = []
        has_clips = False

        for hand_id, item, masks in validated:
            is_video_clip = "pre_start" in item and "pre_end" in item
            entry = {
                k: v
                for k, v in item.items()
                if k
                not in {
                    "video",
                    "source_image",
                    "reveal_image",
                    "masked_image",
                    "revealed_image",
                    "masked_video",
                    "revealed_video",
                    "card_masks",
                    "pre_start",
                    "pre_end",
                    "reveal_start",
                    "reveal_end",
                    "reveal_frame_time",
                    "storyboard_times",
                }
            }

            if is_video_clip:
                has_clips = True
                video = Path(item["video"])
                if not video.is_absolute():
                    video = base_dir / video
                pre_start = float(item["pre_start"])
                pre_end = float(item["pre_end"])
                rev_start = float(item["reveal_start"])
                rev_end = float(item["reveal_end"])
                rev_frame_ts = float(
                    item.get("reveal_frame_time", (rev_start + rev_end) / 2)
                )

                masked_clip_rel = f"clips/{hand_id}_masked.mp4"
                revealed_clip_rel = f"clips/{hand_id}_revealed.mp4"
                masked_img_rel = f"masked/{hand_id}.jpg"
                revealed_img_rel = f"revealed/{hand_id}.jpg"

                mask_video(
                    video,
                    pre_start,
                    pre_end,
                    masks,
                    stage / masked_clip_rel,
                    strip_audio=True,
                )
                extract_clip(
                    video,
                    rev_start,
                    rev_end,
                    stage / revealed_clip_rel,
                    strip_audio=False,
                )

                # Chronological masked storyboard of the pre-showdown clip.
                if "storyboard_times" in item:
                    sample_ts = [float(t) for t in item["storyboard_times"]]
                else:
                    span = pre_end - pre_start
                    sample_ts = [pre_start + span * f for f in STORYBOARD_FRACTIONS]
                sb_frames = [
                    mask_frame(extract_frame(video, ts), masks, mode=mode)
                    for ts in sample_ts
                ]
                sb_labels = [
                    f"{i + 1}/{len(sample_ts)}  T-{max(1, round(pre_end - ts))}s"
                    for i, ts in enumerate(sample_ts)
                ]
                storyboard = build_storyboard(sb_frames, labels=sb_labels)
                storyboard.save(stage / masked_img_rel, quality=88)

                rev_frame = extract_frame(video, rev_frame_ts).resize(
                    (960, 540), Image.Resampling.LANCZOS
                )
                rev_frame.save(stage / revealed_img_rel, quality=88)

                entry["masked_video"] = masked_clip_rel
                entry["revealed_video"] = revealed_clip_rel
                entry["masked_image"] = masked_img_rel
                entry["revealed_image"] = revealed_img_rel
            else:
                if "source_image" in item:
                    pre_frame = Image.open(base_dir / item["source_image"]).convert(
                        "RGB"
                    )
                    post_frame = (
                        Image.open(base_dir / item["reveal_image"]).convert("RGB")
                        if "reveal_image" in item
                        else pre_frame.copy()
                    )
                else:
                    video = Path(item["video"])
                    if not video.is_absolute():
                        video = base_dir / video
                    pre_frame = extract_frame(video, float(item["showdown_time"]))
                    post_frame = extract_frame(video, float(item["reveal_time"]))

                masked = mask_frame(pre_frame, masks, mode=mode)
                masked_rel = f"masked/{hand_id}.png"
                revealed_rel = f"revealed/{hand_id}.png"
                masked_stage = (stage / masked_rel).resolve()
                revealed_stage = (stage / revealed_rel).resolve()
                if not masked_stage.is_relative_to(
                    stage
                ) or not revealed_stage.is_relative_to(stage):
                    raise ValueError(f"Hand id {hand_id!r} escapes output directory")
                masked.save(masked_stage)
                post_frame.save(revealed_stage)
                entry["masked_image"] = masked_rel
                entry["revealed_image"] = revealed_rel

            hands_out.append(entry)

        payload: dict = {"hands": hands_out}
        for key in ("session_id", "session_title", "source_url"):
            if key in raw:
                payload[key] = raw[key]
        (stage / "hands.json").write_text(json.dumps(payload, indent=2))

        subdirs = (
            ("masked", "revealed", "clips") if has_clips else ("masked", "revealed")
        )
        for sub in subdirs:
            (out / sub).mkdir(parents=True, exist_ok=True)
            for src in (stage / sub).iterdir():
                src.replace(out / sub / src.name)
        (stage / "hands.json").replace(out / "hands.json")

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
