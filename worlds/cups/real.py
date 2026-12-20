"""Real-video cup/shell shuffle with detached reveal clip as the answer key.

Each clip directory under ``worlds/cups/clips/<clip_id>/`` contains:
- ``video.mp4``: muted real-world cup shuffle cut strictly before the reveal (0 audio streams).
- ``reveal.mp4``: detached post-shuffle reveal clip kept strictly as the ground-truth key.
- ``clip.json``: number of cups, 0-based final index from left, hidden object, and provenance.

CLI to cut and detach any real cup-shuffle video into a benchmark clip::

    python -m worlds.cups.real detach input.mp4 worlds/cups/clips/my_clip \\
        --start 4.5 --end 19.5 --reveal-start 22.2 --reveal-end 25.5 --answer 2 --cups 3
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

CLIPS_DIR = Path(__file__).parent / "clips"
FPS = 4
WIDTH, HEIGHT = 320, 180
MAX_FRAMES = 120

RULES = (
    "The video is a muted real-world cup or shell-game clip cut strictly before the reveal. "
    "A hidden object (treat, candy, or pea) is placed under one cup and shuffled by real hands "
    "across the table. Final cup positions are numbered from 0 at the left "
    "(0 = leftmost, ..., N-1 = rightmost). Submit the 0-based index where the hidden object ends up."
)


def _audio_stream_count(path: Path) -> int:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(path),
        ],
        text=True,
    )
    return len([line for line in out.splitlines() if line.strip()])


def _video_stream_count(path: Path) -> int:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(path),
        ],
        text=True,
    )
    return len([line for line in out.splitlines() if line.strip()])


def _decode_frames(
    video: Path, fps: int = FPS, size: tuple[int, int] = (WIDTH, HEIGHT)
) -> np.ndarray:
    w, h = size
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video),
            "-vf",
            (
                f"fps={fps},scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"
            ),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )
    frame_bytes = w * h * 3
    if not raw or len(raw) % frame_bytes != 0:
        raise ValueError(f"Failed to decode frames from {video}")
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w, 3).copy()
    if len(frames) > MAX_FRAMES:
        raise ValueError(
            f"Clip {video} has {len(frames)} frames, exceeding MAX_FRAMES={MAX_FRAMES}"
        )
    return frames


def detach_clip(
    source: Path | str,
    out_dir: Path | str,
    *,
    start: float,
    end: float,
    reveal_start: float,
    reveal_end: float,
    answer: int,
    cups: int = 3,
    target: str = "hidden object",
    source_url: str = "",
    creator: str = "",
    crop: str = "",
    fps: int = FPS,
    size: tuple[int, int] = (WIDTH, HEIGHT),
) -> Path:
    """Cut a real cup-shuffle video into a muted observation clip and a detached reveal key."""
    if cups < 2:
        raise ValueError(f"cups must be >= 2, got {cups}")
    if not 0 <= answer < cups:
        raise ValueError(f"answer {answer} out of range for {cups} cups")
    if end <= start or reveal_end <= reveal_start:
        raise ValueError("end must be greater than start for both clip and reveal")
    if reveal_start < end:
        raise ValueError("reveal_start must be >= end so the reveal never leaks into the clip")
    if round((end - start) * fps, 6) > MAX_FRAMES:
        raise ValueError(
            f"Clip duration {end - start:.2f}s at {fps} fps exceeds MAX_FRAMES={MAX_FRAMES}"
        )

    src = Path(source)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w, h = size
    filters = []
    if crop:
        filters.append(f"crop={crop}")
    filters.extend(
        [
            f"fps={fps}",
            f"scale={w}:{h}:force_original_aspect_ratio=decrease",
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
        ]
    )
    vf = ",".join(filters)

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        video_path = stage / "video.mp4"
        reveal_path = stage / "reveal.mp4"
        manifest_path = stage / "clip.json"

        # 1. Muted observation clip cut strictly before the reveal (output-side seek for frame accuracy).
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(src),
                "-ss",
                f"{start:.3f}",
                "-t",
                f"{end - start:.3f}",
                "-an",
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "28",
                "-movflags",
                "+faststart",
                str(video_path),
            ],
            check=True,
        )
        if _audio_stream_count(video_path) != 0 or _video_stream_count(video_path) == 0:
            raise RuntimeError(f"Invalid muted cups clip: {video_path}")

        # 2. Detached reveal clip kept strictly as the verifiable ground-truth answer key.
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(src),
                "-ss",
                f"{reveal_start:.3f}",
                "-t",
                f"{reveal_end - reveal_start:.3f}",
                "-an",
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "28",
                "-movflags",
                "+faststart",
                str(reveal_path),
            ],
            check=True,
        )
        if _video_stream_count(reveal_path) == 0:
            raise RuntimeError(f"Failed to create reveal clip: {reveal_path}")

        manifest = {
            "clip_id": out.name,
            "cups": cups,
            "answer": answer,
            "target": target,
            "source_url": source_url,
            "creator": creator,
            "start": start,
            "end": end,
            "reveal_start": reveal_start,
            "reveal_end": reveal_end,
            "fps": fps,
            "width": w,
            "height": h,
            "video": video_path.name,
            "reveal": reveal_path.name,
        }
        if crop:
            manifest["crop"] = crop
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

        for staged in (video_path, reveal_path, manifest_path):
            os.replace(staged, out / staged.name)
    return out


def load_clips(clips_dir: Path | str = CLIPS_DIR) -> list[dict]:
    root = Path(clips_dir)
    if not root.is_dir():
        return []
    clips = []
    for manifest in sorted(root.glob("*/clip.json")):
        data = json.loads(manifest.read_text())
        data["dir"] = manifest.parent
        data["video_path"] = manifest.parent / data["video"]
        data["reveal_path"] = manifest.parent / data["reveal"]
        clips.append(data)
    return clips


class CupsReal(gym.Env):
    """Real-world cup/shell shuffle where the reveal is detached as the answer key."""

    metadata: ClassVar[dict] = {"render_modes": ["rgb_array"]}

    def __init__(self, clips_dir: Path | str = CLIPS_DIR, render_mode=None):
        self.clips_dir = Path(clips_dir)
        self.clips = load_clips(self.clips_dir)
        if not self.clips:
            raise ValueError(f"No real cups clips found in {self.clips_dir}")
        self.render_mode = render_mode
        max_cups = max(int(c["cups"]) for c in self.clips)
        self.action_space = spaces.Discrete(max_cups)
        self.observation_space = spaces.Box(
            0, 255, shape=(MAX_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8
        )
        self.clip: dict | None = None
        self.video: np.ndarray | None = None
        self.answer: int | None = None
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        idx = (
            int(options["clip_index"]) % len(self.clips)
            if options and "clip_index" in options
            else int(self.np_random.integers(len(self.clips)))
        )
        self.clip = self.clips[idx]
        if _audio_stream_count(self.clip["video_path"]) != 0:
            raise RuntimeError(
                f"Observation video must be muted: {self.clip['video_path']}"
            )
        frames = _decode_frames(
            self.clip["video_path"],
            fps=int(self.clip.get("fps", FPS)),
            size=(
                int(self.clip.get("width", WIDTH)),
                int(self.clip.get("height", HEIGHT)),
            ),
        )
        padded = np.zeros((MAX_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
        padded[: len(frames)] = frames
        self.video = padded
        self.answer = int(self.clip["answer"])
        self.done = False
        info = {
            "statement": RULES,
            "clip_id": self.clip["clip_id"],
            "cups": int(self.clip["cups"]),
            "target": self.clip["target"],
            "frames": len(frames),
            "fps": int(self.clip.get("fps", FPS)),
        }
        return self.video.copy(), info

    def step(self, action):
        if self.done or self.clip is None:
            raise RuntimeError("Call reset() before step().")
        picked = int(action)
        if not 0 <= picked < self.action_space.n:
            raise ValueError(f"Action {picked} out of range for action space")
        self.done = True
        cups = int(self.clip["cups"])
        if picked >= cups:
            verdict = {
                "success": False,
                "reason": (
                    f"picked {picked}, which is not an option for this "
                    f"{cups}-cup clip (reveal was {self.answer})"
                ),
                "answer": self.answer,
                "reveal": str(self.clip["reveal_path"]),
            }
            return self.video.copy(), 0.0, True, False, verdict
        ok = picked == self.answer
        verdict = {
            "success": ok,
            "reason": (
                "tracked hidden object to reveal"
                if ok
                else f"picked {picked}, reveal was {self.answer}"
            ),
            "answer": self.answer,
            "reveal": str(self.clip["reveal_path"]),
        }
        return self.video.copy(), float(ok), True, False, verdict

    def render(self):
        if self.video is None:
            return None
        return self.video[0].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("detach", help="Cut and detach a real cup-shuffle clip + reveal key")
    p.add_argument("source", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    p.add_argument("--reveal-start", type=float, required=True)
    p.add_argument("--reveal-end", type=float, required=True)
    p.add_argument("--answer", type=int, required=True)
    p.add_argument("--cups", type=int, default=3)
    p.add_argument("--target", default="hidden object")
    p.add_argument("--source-url", default="")
    p.add_argument("--creator", default="")
    p.add_argument("--crop", default="")
    args = parser.parse_args()
    if args.cmd == "detach":
        out = detach_clip(
            args.source,
            args.out_dir,
            start=args.start,
            end=args.end,
            reveal_start=args.reveal_start,
            reveal_end=args.reveal_end,
            answer=args.answer,
            cups=args.cups,
            target=args.target,
            source_url=args.source_url,
            creator=args.creator,
            crop=args.crop,
        )
        print(out)


if __name__ == "__main__":
    main()
