"""Real-video lip reading with detached audio as the ground-truth answer key.

Each clip directory under ``worlds/lipread/clips/<clip_id>/`` contains:
- ``video.mp4``: muted real-world video (verified 0 audio streams) shown to the agent.
- ``audio_key.m4a``: detached audio track kept strictly as the ground-truth answer key.
- ``clip.json``: verified transcript, plausible distractors, and provenance metadata.

CLI to detach any real video into a benchmark clip::

    python -m worlds.lipread.real detach input.mp4 worlds/lipread/clips/my_clip \\
        --start 12.0 --duration 4.0 --transcript "exact spoken sentence"
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

CLIPS_DIR = Path(__file__).parent / "clips"
FPS = 12
WIDTH, HEIGHT = 320, 180
MAX_FRAMES = 120

RULES_CHOICE = (
    "You are watching a muted real-world video clip of a person speaking (the audio track "
    "was detached and kept as the answer key). Read their lips and pick the exact sentence "
    "they say from the numbered list."
)
RULES_TRANSCRIBE = (
    "You are watching a muted real-world video clip of a person speaking (the audio track "
    "was detached and kept as the answer key). Read their lips and submit the exact words "
    "they say."
)


def _audio_stream_count(path: Path) -> int:
    """Return the number of audio streams in a media file using ffprobe."""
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


def _decode_frames(video: Path, fps: int = FPS, size: tuple[int, int] = (WIDTH, HEIGHT)) -> np.ndarray:
    """Decode a muted MP4 into an RGB uint8 array of shape (T, H, W, 3)."""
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
    return frames[:MAX_FRAMES]


def detach_clip(
    source: Path | str,
    out_dir: Path | str,
    *,
    start: float = 0.0,
    duration: float | None = None,
    transcript: str,
    distractors: list[str] | None = None,
    source_url: str = "",
    speaker: str = "",
    fps: int = FPS,
    size: tuple[int, int] = (WIDTH, HEIGHT),
) -> Path:
    """Split ``source`` into muted ``video.mp4``, detached ``audio_key.m4a``, and ``clip.json``."""
    source = Path(source)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    video_path = out / "video.mp4"
    audio_path = out / "audio_key.m4a"
    w, h = size

    seek = ["-ss", f"{start:.3f}"]
    dur = ["-t", f"{duration:.3f}"] if duration is not None else []

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            *seek,
            "-i",
            str(source),
            *dur,
            "-an",
            "-vf",
            (
                f"fps={fps},scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"
            ),
            "-c:v",
            "libx264",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video_path),
        ],
        check=True,
    )
    if _audio_stream_count(video_path) != 0:
        raise RuntimeError(f"Muted video {video_path} still contains an audio stream")

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            *seek,
            "-i",
            str(source),
            *dur,
            "-vn",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            str(audio_path),
        ],
        check=True,
    )
    if _audio_stream_count(audio_path) < 1:
        raise RuntimeError(f"Detached audio key {audio_path} has no audio stream")

    meta = {
        "clip_id": out.name,
        "transcript": transcript.strip(),
        "distractors": [d.strip() for d in (distractors or []) if d.strip()],
        "source_url": source_url,
        "speaker": speaker,
        "start_s": round(start, 3),
        "duration_s": round(duration, 3) if duration is not None else None,
        "fps": fps,
        "width": w,
        "height": h,
        "video": video_path.name,
        "audio_key": audio_path.name,
    }
    (out / "clip.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out


def normalize_words(text: str) -> list[str]:
    """Lowercase alphanumeric tokens for word-error-rate grading."""
    return re.findall(r"[a-z0-9']+", text.lower())


def word_accuracy(predicted: str, reference: str) -> float:
    """1 - WER clipped to [0, 1] using Levenshtein edit distance on word tokens."""
    ref = normalize_words(reference)
    hyp = normalize_words(predicted)
    if not ref:
        return 1.0 if not hyp else 0.0
    prev = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, 1):
        curr = [i]
        for j, h_tok in enumerate(hyp, 1):
            cost = 0 if r_tok == h_tok else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return max(0.0, 1.0 - prev[-1] / len(ref))


def load_clips(clips_dir: Path | str = CLIPS_DIR) -> list[dict]:
    """Load all bundled real-video lip-reading clips sorted by clip_id."""
    root = Path(clips_dir)
    clips: list[dict] = []
    if not root.exists():
        return clips
    for meta_path in sorted(root.glob("*/clip.json")):
        meta = json.loads(meta_path.read_text())
        meta["dir"] = meta_path.parent
        meta["video_path"] = meta_path.parent / meta["video"]
        meta["audio_key_path"] = meta_path.parent / meta["audio_key"]
        clips.append(meta)
    return clips


class LipReadReal(gym.Env):
    """Read a real speaker's lips from a muted video clip with detached audio ground truth."""

    metadata: ClassVar[dict[str, object]] = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        render_mode: str | None = None,
        clips_dir: Path | str = CLIPS_DIR,
        choices: int = 8,
        mode: str = "choice",
    ):
        if mode not in ("choice", "transcribe"):
            raise ValueError(f"mode must be 'choice' or 'transcribe', got {mode!r}")
        if choices < 2:
            raise ValueError("Need at least two choices")
        self.render_mode = render_mode
        self.clips = load_clips(clips_dir)
        if not self.clips:
            raise ValueError(f"No clips found in {clips_dir}")
        self.choices = choices
        self.mode = mode
        self.observation_space = spaces.Box(
            0, 255, shape=(MAX_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8
        )
        self.action_space = (
            spaces.Discrete(choices)
            if mode == "choice"
            else spaces.Text(max_length=256)
        )
        self.clip: dict | None = None
        self.frames: np.ndarray | None = None
        self.sentences: list[str] = []
        self.said: int | None = None
        self.done = True

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        idx = int(self.np_random.integers(len(self.clips)))
        if options and "clip_index" in options:
            idx = int(options["clip_index"]) % len(self.clips)
        self.clip = self.clips[idx]
        if _audio_stream_count(self.clip["video_path"]) != 0:
            raise RuntimeError(
                f"Observation video {self.clip['video_path']} must not contain audio"
            )
        raw_frames = _decode_frames(
            self.clip["video_path"], fps=self.clip["fps"], size=(WIDTH, HEIGHT)
        )
        self.frames = raw_frames
        truth = self.clip["transcript"]
        pool = list(self.clip["distractors"])
        # Pad distractors from other clips if a custom clip has fewer than choices - 1.
        if len(pool) < self.choices - 1:
            others = [
                c["transcript"] for c in self.clips if c["transcript"] != truth
            ]
            pool.extend(others)
        self.np_random.shuffle(pool)
        picked = pool[: self.choices - 1]
        self.sentences = [truth, *picked]
        order = self.np_random.permutation(len(self.sentences))
        self.sentences = [self.sentences[int(i)] for i in order]
        self.said = self.sentences.index(truth)
        self.done = False

        padded = np.zeros((MAX_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
        padded[: len(raw_frames)] = raw_frames
        info = {
            "clip_id": self.clip["clip_id"],
            "frames": len(raw_frames),
            "fps": self.clip["fps"],
            "mode": self.mode,
            "statement": RULES_CHOICE if self.mode == "choice" else RULES_TRANSCRIBE,
        }
        if self.mode == "choice":
            info["sentences"] = list(self.sentences)
        return padded, info

    def step(self, action):
        if self.done or self.clip is None or self.said is None:
            raise RuntimeError("Call reset() before step()")
        self.done = True
        truth = self.clip["transcript"]
        if self.mode == "choice":
            if isinstance(action, (bool, np.bool_)) or not isinstance(
                action, (int, np.integer)
            ):
                raise ValueError(f"Expected integer choice, got {action!r}")
            pick = int(action)
            if not 0 <= pick < len(self.sentences):
                raise ValueError(
                    f"Choice {pick} out of range for {len(self.sentences)} sentences"
                )
            ok = pick == self.said
            reward = 1.0 if ok else 0.0
            verdict = {
                "success": ok,
                "reason": "matched detached audio transcript" if ok else "wrong sentence",
                "picked": pick,
                "said": self.said,
                "transcript": truth,
                "audio_key": str(self.clip["audio_key_path"]),
            }
        else:
            if not isinstance(action, str):
                raise ValueError(f"Expected string transcript, got {action!r}")
            acc = word_accuracy(action, truth)
            ok = acc >= 0.8
            reward = float(acc)
            verdict = {
                "success": ok,
                "word_accuracy": round(acc, 4),
                "reason": f"word accuracy {acc:.2f}",
                "predicted": action,
                "transcript": truth,
                "audio_key": str(self.clip["audio_key_path"]),
            }
        padded = np.zeros((MAX_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
        if self.frames is not None:
            padded[: len(self.frames)] = self.frames
        return padded, reward, True, False, verdict

    def render(self):
        if self.frames is None or len(self.frames) == 0:
            return None
        return self.frames[len(self.frames) // 2].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("detach", help="Detach audio from a real video into a clip")
    p.add_argument("source", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--transcript", required=True)
    p.add_argument("--distractor", action="append", default=[])
    p.add_argument("--source-url", default="")
    p.add_argument("--speaker", default="")
    args = parser.parse_args()
    if args.cmd == "detach":
        out = detach_clip(
            args.source,
            args.out_dir,
            start=args.start,
            duration=args.duration,
            transcript=args.transcript,
            distractors=args.distractor,
            source_url=args.source_url,
            speaker=args.speaker,
        )
        print(out)


if __name__ == "__main__":
    main()
