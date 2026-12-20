"""Real-audio keystroke recognition with bundled MacBook Pro iPhone & Zoom WAV recordings.

Each clip directory under ``worlds/keysound/clips/<clip_id>/`` contains:
- ``audio.wav``: 16-bit mono WAV of unlabelled real held-out keystrokes (presses 15..24).
- ``calibration.wav`` (or a shared device calibration under ``clips/calibrations/<id>/``):
  16-bit mono WAV of labelled real calibration keystrokes (presses 0..N-1), strictly disjoint
  from the held-out test presses.
- ``clip.json``: metadata, calibration press timestamps, and detached ground-truth ``answer``
  (never exposed in ``reset()`` info).

Source dataset: JBFH-Dev/Keystroke-Datasets (MIT license, real MacBook Pro keystrokes
recorded on an iPhone and over Zoom).

CLI to build a clip from a directory of per-key WAV files::

    python -m worlds.keysound.real build /path/to/MBPWavs worlds/keysound/clips/my_clip \\
        --text "secretsalonclear" --alphabet "aeiorstnlc" --device mbp_iphone
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import KEYS, LETTERS, PASS, distance, spectrogram

CLIPS_DIR = Path(__file__).parent / "clips"
RATE = 16000
MAX_SECONDS = 30
MAX_SAMPLES = RATE * MAX_SECONDS
BEFORE, AFTER, SPACING = 0.04, 0.24, 0.32
TOTAL_PRESSES = 25
HELD_OUT_START = 15
SOURCE_URL = "https://github.com/JBFH-Dev/Keystroke-Datasets"
SOURCE_LICENSE = "MIT"
SOURCE_CREATOR = "JBFH-Dev (Harrison et al., 2023)"


def _read_wav_pcm(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as fh:
        if fh.getnchannels() != 1 or fh.getsampwidth() != 2:
            raise ValueError(f"Expected 16-bit mono WAV: {path}")
        rate = fh.getframerate()
        raw = np.frombuffer(fh.readframes(fh.getnframes()), dtype="<i2")
    return raw.astype(np.float32) / 32768.0, rate


def _write_wav_pcm(path: Path, audio: np.ndarray, rate: int) -> None:
    clipped = np.clip(audio, -1.0, 1.0)
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(rate)
        fh.writeframes((clipped * 32767.0).astype("<i2").tobytes())


def _decode_source_wav(path: Path, rate: int = RATE) -> np.ndarray:
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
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
        raise ValueError(f"Failed to decode audio from {path}")
    return np.frombuffer(raw, dtype="<f4").copy()


def _extract_presses(audio: np.ndarray, rate: int = RATE, count: int = TOTAL_PRESSES) -> list[np.ndarray]:
    """Extract the loudest well-separated keystroke onsets in chronological order."""
    step = max(1, rate // 500)
    n_frames = len(audio) // step
    if n_frames == 0:
        raise ValueError("Source audio is too short to extract keystrokes")
    level = np.sqrt((audio[: n_frames * step].reshape(-1, step) ** 2).mean(axis=1))
    taken: list[int] = []
    for i in np.argsort(level)[::-1]:
        if all(abs(int(i) - j) > int(0.2 * (rate / step)) for j in taken):
            taken.append(int(i))
        if len(taken) == count:
            break
    if len(taken) < count:
        raise ValueError(f"Expected {count} keystrokes, found only {len(taken)}")
    starts = []
    for peak in sorted(taken):
        rise = peak
        while rise > 0 and level[rise - 1] > 0.2 * level[peak] and peak - rise < 25:
            rise -= 1
        starts.append(rise * step)
    clip_len = int((BEFORE + AFTER) * rate)
    return [
        audio[max(0, s - int(BEFORE * rate)) : max(0, s - int(BEFORE * rate)) + clip_len]
        for s in starts
    ]


def _splice(
    clips: dict[str, list[np.ndarray]],
    plan: list[tuple[str, int]],
    *,
    rate: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[list[float | str]]]:
    total = int((len(plan) * (SPACING + 0.06) + 1.0) * rate)
    buf = np.zeros(total, dtype=np.float32)
    presses: list[list[float | str]] = []
    t = 0.25
    for key, idx in plan:
        snippet = clips[key][idx]
        at = int(t * rate)
        if at + len(snippet) > len(buf):
            buf = np.pad(buf, (0, at + len(snippet) - len(buf) + rate))
        buf[at : at + len(snippet)] += snippet
        presses.append([round(t + BEFORE, 4), key])
        t += SPACING + float(rng.uniform(0.0, 0.05))
    buf = buf[: int((t + 0.3) * rate)]
    peak = float(np.abs(buf).max())
    if peak > 0:
        buf = buf / peak * 0.9
    return buf, presses


def build_clip(
    source_dir: Path | str,
    out_dir: Path | str,
    *,
    text: str,
    alphabet: str,
    device: str,
    description: str = "",
    calibration_presses: int = 6,
    seed: int = 0,
    rate: int = RATE,
    calibration_id: str | None = None,
    calibration_root: Path | str | None = None,
    source_url: str = SOURCE_URL,
    creator: str = SOURCE_CREATOR,
) -> Path:
    """Build a real-keystroke episode with disjoint calibration and held-out test presses."""
    src = Path(source_dir)
    out = Path(out_dir)
    clean_alphabet = "".join(dict.fromkeys(alphabet.lower()))
    clean_text = text.lower()
    if not clean_alphabet or any(ch not in LETTERS for ch in clean_alphabet):
        raise ValueError("alphabet must contain lowercase a-z letters")
    if not clean_text or any(ch not in clean_alphabet for ch in clean_text):
        raise ValueError("text must be non-empty and use only letters from alphabet")
    if not 1 <= calibration_presses <= HELD_OUT_START:
        raise ValueError(f"calibration_presses must be in 1..{HELD_OUT_START}")

    rng = np.random.default_rng(seed)
    clips: dict[str, list[np.ndarray]] = {}
    files = {p.stem.lower(): p for p in src.iterdir() if p.is_file()}
    for key in clean_alphabet:
        if key not in files:
            raise FileNotFoundError(f"Missing per-key WAV for '{key}' in {src}")
        clips[key] = _extract_presses(_decode_source_wav(files[key], rate=rate), rate=rate)

    test_plan = [(ch, int(rng.integers(HELD_OUT_START, TOTAL_PRESSES))) for ch in clean_text]
    test_audio, test_presses = _splice(clips, test_plan, rate=rate, rng=rng)
    if len(test_audio) > MAX_SAMPLES:
        raise ValueError(f"Test clip exceeds MAX_SAMPLES ({len(test_audio)} > {MAX_SAMPLES})")

    cal_meta: dict[str, object] = {}
    cal_audio: np.ndarray | None = None
    cal_presses: list[list[float | str]] = []
    if calibration_id and calibration_root is not None:
        cal_dir = Path(calibration_root) / calibration_id
        cal_json = cal_dir / "calibration.json"
        if not (cal_dir / "calibration.wav").is_file() or not cal_json.is_file():
            cal_dir.mkdir(parents=True, exist_ok=True)
            cal_plan = [(k, i) for i in range(calibration_presses) for k in clean_alphabet]
            cal_audio, cal_presses = _splice(
                clips, cal_plan, rate=rate, rng=np.random.default_rng(0)
            )
            with tempfile.TemporaryDirectory(dir=cal_dir) as ctmp:
                cstage = Path(ctmp)
                _write_wav_pcm(cstage / "calibration.wav", cal_audio, rate)
                (cstage / "calibration.json").write_text(
                    json.dumps(
                        {
                            "calibration_id": calibration_id,
                            "device": device,
                            "alphabet": clean_alphabet,
                            "sample_rate": rate,
                            "presses_per_key": calibration_presses,
                            "presses": cal_presses,
                        },
                        indent=2,
                    )
                    + "\n"
                )
                for name in ("calibration.wav", "calibration.json"):
                    os.replace(cstage / name, cal_dir / name)
        cal_meta["calibration_id"] = calibration_id
    else:
        cal_plan = [(k, i) for i in range(calibration_presses) for k in clean_alphabet]
        cal_audio, cal_presses = _splice(clips, cal_plan, rate=rate, rng=rng)
        cal_meta["calibration_presses"] = cal_presses

    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        audio_path = stage / "audio.wav"
        manifest_path = stage / "clip.json"
        staged_files = [audio_path, manifest_path]
        _write_wav_pcm(audio_path, test_audio, rate)
        if cal_audio is not None and not calibration_id:
            cal_path = stage / "calibration.wav"
            _write_wav_pcm(cal_path, cal_audio, rate)
            staged_files.append(cal_path)

        manifest = {
            "clip_id": out.name,
            "device": device,
            "description": description or f"{device} real keystrokes",
            "alphabet": clean_alphabet,
            "sample_rate": rate,
            "duration_s": round(len(test_audio) / rate, 3),
            "answer": clean_text,
            "test_presses": test_presses,
            "source_url": source_url,
            "license": SOURCE_LICENSE,
            "creator": creator,
            **cal_meta,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        for staged in staged_files:
            os.replace(staged, out / staged.name)
    return out


def load_clips(clips_dir: Path | str = CLIPS_DIR) -> list[dict]:
    root = Path(clips_dir)
    if not root.is_dir():
        return []
    clips = []
    for manifest_path in sorted(root.glob("*/clip.json")):
        if manifest_path.parent.name == "calibrations":
            continue
        data = json.loads(manifest_path.read_text())
        audio_path = manifest_path.parent / "audio.wav"
        if not audio_path.is_file():
            continue
        cal_id = data.get("calibration_id")
        if cal_id:
            cal_dir = root / "calibrations" / cal_id
            cal_wav = cal_dir / "calibration.wav"
            cal_json = cal_dir / "calibration.json"
            if not cal_wav.is_file() or not cal_json.is_file():
                continue
            cal_data = json.loads(cal_json.read_text())
            cal_presses = [(float(t), str(k)) for t, k in cal_data["presses"]]
        else:
            cal_wav = manifest_path.parent / "calibration.wav"
            if not cal_wav.is_file():
                continue
            cal_presses = [(float(t), str(k)) for t, k in data["calibration_presses"]]
        data["audio"] = audio_path
        data["calibration_wav"] = cal_wav
        data["calibration_presses_parsed"] = cal_presses
        clips.append(data)
    return clips


class KeysoundReal(gym.Env):
    """Real-audio keystroke recognition with bundled MacBook Pro iPhone & Zoom WAV clips.

    One submission per episode: given labelled calibration keystrokes and an unlabelled
    held-out recording on the same keyboard, submit the sequence of keys pressed.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(
        self,
        clips_dir: Path | str = CLIPS_DIR,
        render_mode: str | None = None,
    ):
        self.clips_dir = Path(clips_dir)
        self.render_mode = render_mode
        self.clips = load_clips(self.clips_dir)
        if not self.clips:
            raise ValueError(f"No clips found in {self.clips_dir}")
        self.observation_space = spaces.Box(-1.0, 1.0, (MAX_SAMPLES,), dtype=np.float32)
        self.action_space = spaces.Text(min_length=0, max_length=4096, charset=KEYS)
        self._clip: dict | None = None
        self.audio = np.zeros(MAX_SAMPLES, dtype=np.float32)
        self.rate = RATE
        self.samples = 0
        self.answer = ""
        self.guess: str | None = ""

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        if "clip_id" in options:
            matches = [c for c in self.clips if c["clip_id"] == options["clip_id"]]
            if not matches:
                raise ValueError(f"Unknown clip_id: {options['clip_id']}")
            clip = matches[0]
        elif "clip_index" in options:
            clip = self.clips[int(options["clip_index"]) % len(self.clips)]
        else:
            clip = self.clips[int(self.np_random.integers(len(self.clips)))]

        heard, rate = _read_wav_pcm(clip["audio"])
        cal_audio, cal_rate = _read_wav_pcm(clip["calibration_wav"])
        if cal_rate != rate:
            raise ValueError(f"Sample rate mismatch: {cal_rate} != {rate}")
        if len(heard) > MAX_SAMPLES:
            raise ValueError(f"Clip {clip['clip_id']} exceeds MAX_SAMPLES")

        self._clip = clip
        self.rate = rate
        self.samples = len(heard)
        self.audio = np.zeros(MAX_SAMPLES, dtype=np.float32)
        self.audio[: self.samples] = heard
        self.answer = str(clip["answer"])
        self.guess = None

        info = {
            "clip_id": clip["clip_id"],
            "device": clip["device"],
            "description": clip["description"],
            "alphabet": clip["alphabet"],
            "sample_rate": self.rate,
            "samples": self.samples,
            "keys": len(self.answer),
            "calibration": {
                "audio": cal_audio,
                "presses": list(clip["calibration_presses_parsed"]),
            },
            "source_url": clip.get("source_url", ""),
            "license": clip.get("license", ""),
            "creator": clip.get("creator", ""),
        }
        return self.audio, info

    def step(self, action):
        if self.guess is not None or self._clip is None:
            raise RuntimeError("Call reset() before step(), and submit once per episode")
        if not isinstance(action, str) or any(key not in KEYS for key in action):
            raise ValueError(
                "Submit the keys as letters, spaces, < for backspace and ? for other keys"
            )
        self.guess = action
        errors = distance(action, self.answer)
        accuracy = max(0.0, 1.0 - errors / len(self.answer))
        info = {
            "clip_id": self._clip["clip_id"],
            "device": self._clip["device"],
            "errors": errors,
            "keys": len(self.answer),
            "accuracy": accuracy,
            "success": accuracy >= PASS,
            "reason": "keys recovered" if accuracy >= PASS else "too many wrong keys",
        }
        return self.audio, accuracy, True, False, info

    def render(self):
        return spectrogram(self.audio[: self.samples], self.rate)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build real Keysound clips from per-key WAVs.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="Build a clip with disjoint calibration and held-out test presses.")
    p.add_argument("source_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--text", required=True)
    p.add_argument("--alphabet", required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--description", default="")
    p.add_argument("--calibration-presses", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--calibration-id", default=None)
    p.add_argument("--calibration-root", type=Path, default=None)
    args = parser.parse_args()
    out = build_clip(
        args.source_dir,
        args.out_dir,
        text=args.text,
        alphabet=args.alphabet,
        device=args.device,
        description=args.description,
        calibration_presses=args.calibration_presses,
        seed=args.seed,
        calibration_id=args.calibration_id,
        calibration_root=args.calibration_root,
    )
    print(f"Built {out}")


if __name__ == "__main__":
    main()
