"""Real-audio deception detection with detached reveal audio as the ground-truth answer key.

Each clip directory under ``worlds/voicelie/clips/<clip_id>/`` contains:
- ``audio.m4a``: real unscripted speech / Q&A cut strictly before the verdict or reveal.
- ``reveal.m4a``: detached reveal/verdict audio kept strictly as the ground-truth answer key.
- ``clip.json``: candidate statements (or Truth/Deception), 0-based lie/verdict index,
  optional Q&A transcript, and provenance metadata.

CLI to cut and detach any real interview/game clip into a benchmark clip::

    python -m worlds.voicelie.real detach input.mp4 worlds/voicelie/clips/my_clip \\
        --start 15.5 --end 41.0 --reveal-start 48.0 --reveal-end 58.5 \\
        --statement "Claim A" --statement "Claim B" --statement "Claim C" --answer 1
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
RATE = 16000
MAX_SECONDS = 60
MAX_SAMPLES = RATE * MAX_SECONDS

RULES_TWO_TRUTHS = (
    "The recording is a real, unscripted Two Truths and One Lie round (including follow-up "
    "questioning), cut right before the guess and reveal. Exactly one of the listed statements "
    "is the lie. Submit the 0-based index of the statement that is a lie."
)
RULES_TRUTH_OR_LIE = (
    "The recording is a real polygraph interview Q&A cut right before the operator's verdict. "
    "Determine whether the speaker's answer is Truth (0) or Deception (1). Submit 0 or 1."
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


def _decode_audio(audio: Path, rate: int = RATE) -> np.ndarray:
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(audio),
            "-ac",
            "1",
            "-ar",
            str(rate),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    if not raw or len(raw) % 4 != 0:
        raise ValueError(f"Failed to decode audio from {audio}")
    samples = np.frombuffer(raw, dtype=np.float32).copy()
    return np.clip(samples[:MAX_SAMPLES], -1.0, 1.0)


def _spectrogram_image(samples: np.ndarray, width: int = 640, height: int = 180) -> np.ndarray:
    """Render a compact log-magnitude spectrogram (0-4 kHz) as an RGB uint8 image."""
    win = 512
    hop = max(1, (len(samples) - win) // max(1, width))
    if len(samples) < win:
        return np.zeros((height, width, 3), dtype=np.uint8)
    hann = np.hanning(win).astype(np.float32)
    cols = []
    for start in range(0, len(samples) - win + 1, hop):
        spec = np.abs(np.fft.rfft(samples[start : start + win] * hann))
        cols.append(spec[: win // 4])  # 0..4 kHz at 16 kHz sample rate
        if len(cols) >= width:
            break
    grid = np.log1p(np.stack(cols, axis=1))  # (freq, time)
    top = float(grid.max()) or 1.0
    norm = np.clip(grid / top, 0.0, 1.0)
    norm = norm[::-1]  # low freq at bottom
    y_idx = np.linspace(0, norm.shape[0] - 1, height).astype(int)
    x_idx = np.linspace(0, norm.shape[1] - 1, width).astype(int)
    resized = norm[np.ix_(y_idx, x_idx)]
    # Simple inferno-like RGB palette.
    r = np.clip(resized * 2.0, 0.0, 1.0)
    g = np.clip((resized - 0.35) * 1.8, 0.0, 1.0)
    b = np.clip(np.sin(resized * np.pi) * 0.8, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255).astype(np.uint8)


def detach_clip(
    source: Path | str,
    out_dir: Path | str,
    *,
    start: float,
    end: float,
    reveal_start: float,
    reveal_end: float,
    statements: list[str],
    answer: int,
    task: str = "two_truths",
    transcript: str = "",
    source_url: str = "",
    speaker: str = "",
) -> Path:
    """Cut a real video/audio into an audio-only observation and a detached reveal key."""
    if not statements or not 0 <= answer < len(statements):
        raise ValueError(f"answer {answer} out of range for {len(statements)} statements")
    if end <= start or reveal_end <= reveal_start:
        raise ValueError("end must be greater than start for both clip and reveal")
    if reveal_start < end:
        raise ValueError("reveal_start must be >= end so the verdict never leaks into the clip")

    src = Path(source)
    out = Path(out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        audio_path = stage / "audio.m4a"
        reveal_path = stage / "reveal.m4a"
        manifest_path = stage / "clip.json"

        # 1. Audio-only observation clip cut strictly before the verdict/reveal.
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
                "-vn",
                "-c:a",
                "aac",
                "-b:a",
                "64k",
                str(audio_path),
            ],
            check=True,
        )
        if _audio_stream_count(audio_path) == 0 or _video_stream_count(audio_path) != 0:
            raise RuntimeError(f"Observation clip must be audio-only: {audio_path}")

        # 2. Detached reveal/verdict audio kept strictly as the ground-truth answer key.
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
                "-vn",
                "-c:a",
                "aac",
                "-b:a",
                "64k",
                str(reveal_path),
            ],
            check=True,
        )
        if _audio_stream_count(reveal_path) == 0:
            raise RuntimeError(f"Failed to detach reveal audio: {reveal_path}")

        manifest = {
            "clip_id": out.name,
            "task": task,
            "statements": statements,
            "answer": answer,
            "transcript": transcript,
            "speaker": speaker,
            "source_url": source_url,
            "start": start,
            "end": end,
            "reveal_start": reveal_start,
            "reveal_end": reveal_end,
            "audio": audio_path.name,
            "reveal": reveal_path.name,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

        out.mkdir(parents=True, exist_ok=True)
        for staged in (audio_path, reveal_path, manifest_path):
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
        data["audio_path"] = manifest.parent / data["audio"]
        data["reveal_path"] = manifest.parent / data["reveal"]
        clips.append(data)
    return clips


class VoiceLieReal(gym.Env):
    """Real-audio deception detection with detached reveal audio as the answer key."""

    metadata: ClassVar[dict] = {"render_modes": ["rgb_array"]}

    def __init__(self, clips_dir: Path | str = CLIPS_DIR, render_mode=None):
        self.clips_dir = Path(clips_dir)
        self.clips = load_clips(self.clips_dir)
        if not self.clips:
            raise ValueError(f"No real voicelie clips found in {self.clips_dir}")
        self.render_mode = render_mode
        max_opts = max(len(c["statements"]) for c in self.clips)
        self.action_space = spaces.Discrete(max_opts)
        self.observation_space = spaces.Box(
            -1.0, 1.0, shape=(MAX_SAMPLES,), dtype=np.float32
        )
        self.clip: dict | None = None
        self.samples: np.ndarray | None = None
        self.n_samples: int = 0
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
        if _video_stream_count(self.clip["audio_path"]) != 0:
            raise RuntimeError(
                f"Observation clip must be audio-only: {self.clip['audio_path']}"
            )
        raw = _decode_audio(self.clip["audio_path"])
        padded = np.zeros((MAX_SAMPLES,), dtype=np.float32)
        padded[: len(raw)] = raw
        self.samples = padded
        self.n_samples = len(raw)
        self.answer = int(self.clip["answer"])
        self.done = False
        rules = (
            RULES_TRUTH_OR_LIE
            if self.clip.get("task") == "truth_or_lie"
            else RULES_TWO_TRUTHS
        )
        info = {
            "statement": rules,
            "clip_id": self.clip["clip_id"],
            "task": self.clip.get("task", "two_truths"),
            "statements": list(self.clip["statements"]),
            "transcript": self.clip.get("transcript", ""),
            "sample_rate": RATE,
            "samples": self.n_samples,
            "duration": round(self.n_samples / RATE, 2),
        }
        return self.samples.copy(), info

    def spectrogram(self) -> np.ndarray:
        if self.samples is None:
            raise RuntimeError("Call reset() before spectrogram().")
        return _spectrogram_image(self.samples[: self.n_samples])

    def step(self, action):
        if self.done or self.clip is None:
            raise RuntimeError("Call reset() before step().")
        picked = int(action)
        if not 0 <= picked < self.action_space.n:
            raise ValueError(f"Action {picked} out of range for action space")
        self.done = True
        if picked >= len(self.clip["statements"]):
            verdict = {
                "success": False,
                "reason": (
                    f"picked {picked}, which is not an option for this "
                    f"{len(self.clip['statements'])}-choice clip (reveal was {self.answer})"
                ),
                "answer": self.answer,
                "reveal": str(self.clip["reveal_path"]),
            }
            return self.samples.copy(), 0.0, True, False, verdict
        ok = picked == self.answer
        verdict = {
            "success": ok,
            "reason": (
                "matched detached reveal verdict"
                if ok
                else f"picked {picked}, reveal was {self.answer}"
            ),
            "answer": self.answer,
            "reveal": str(self.clip["reveal_path"]),
        }
        return self.samples.copy(), float(ok), True, False, verdict

    def render(self):
        if self.samples is None:
            return None
        return self.spectrogram()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("detach", help="Cut and detach a real audio clip + reveal key")
    p.add_argument("source", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    p.add_argument("--reveal-start", type=float, required=True)
    p.add_argument("--reveal-end", type=float, required=True)
    p.add_argument("--statement", action="append", required=True)
    p.add_argument("--answer", type=int, required=True)
    p.add_argument("--task", default="two_truths", choices=("two_truths", "truth_or_lie"))
    p.add_argument("--transcript", default="")
    p.add_argument("--source-url", default="")
    p.add_argument("--speaker", default="")
    args = parser.parse_args()
    if args.cmd == "detach":
        out = detach_clip(
            args.source,
            args.out_dir,
            start=args.start,
            end=args.end,
            reveal_start=args.reveal_start,
            reveal_end=args.reveal_end,
            statements=args.statement,
            answer=args.answer,
            task=args.task,
            transcript=args.transcript,
            source_url=args.source_url,
            speaker=args.speaker,
        )
        print(out)


if __name__ == "__main__":
    main()
