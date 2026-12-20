"""Real-video Chess Retrograde Analysis with detached full-game video as the answer key.

Each clip directory under ``worlds/retro/clips/<clip_id>/`` contains:
- ``video.mp4``: muted real-camera clip of the settled physical chessboard after ``N`` moves
  (hands off the board, no 2D board overlay).
- ``game_key.mp4``: detached full-game video from move 1 leading up to that exact position,
  kept strictly as the verifiable ground-truth answer key.
- ``clip.json``: orientation notes, ply count, detached ``target_fen`` and ``moves`` (UCI),
  and provenance metadata.

CLI to cut and detach any real over-the-board chess video::

    python -m worlds.retro.real detach game.mp4 worlds/retro/clips/my_clip \\
        --game-start 18.0 --game-end 55.0 --start 56.0 --end 61.0 \\
        --moves "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 d2d4 e5d4 f3g5" \\
        --orientation "White is on the left, Black on the right; a1 is top-left (near clock), h1 is bottom-left."
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import ClassVar

import chess
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import LONGEST, grade

CLIPS_DIR = Path(__file__).parent / "clips"
FPS = 2
WIDTH, HEIGHT = 480, 320
MAX_FRAMES = 24

RULES_TEMPLATE = (
    "The pictures are frames from a real muted camera clip of a physical wooden chessboard "
    "after exactly {white_moves} moves by White and {black_moves} moves by Black ({plies} half-moves "
    "total, so it is {side_to_move}'s turn). {orientation} "
    "The game began from the standard chess starting position. Find any legal game of exactly "
    "{plies} half-moves that reaches the exact physical board position shown. Submit all {plies} "
    "moves in UCI notation separated by spaces (e.g. e2e4 e7e5; castling is e1g1/e8g8; promotion "
    "appends q/r/b/n)."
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
                f"fps={fps}:eof_action=pass,scale={w}:{h}:force_original_aspect_ratio=decrease,"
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
        raise ValueError(f"Failed to decode video frames from {video}")
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w, 3).copy()
    if len(frames) > MAX_FRAMES:
        raise ValueError(f"Clip {video} has {len(frames)} frames (> MAX_FRAMES={MAX_FRAMES})")
    return frames


def _validate_moves(moves_text: str) -> tuple[list[str], str, int]:
    tokens = [tok.lower() for tok in moves_text.split() if tok.strip()]
    if not (2 <= len(tokens) <= LONGEST):
        raise ValueError(f"Expected 2..{LONGEST} moves, got {len(tokens)}")
    board = chess.Board()
    for idx, tok in enumerate(tokens, 1):
        try:
            mv = chess.Move.from_uci(tok)
        except ValueError as err:
            raise ValueError(f"Invalid UCI move #{idx}: {tok!r}") from err
        if mv not in board.legal_moves:
            raise ValueError(f"Illegal move #{idx}: {tok!r}")
        board.push(mv)
    return tokens, board.board_fen(), 32 - len(board.piece_map())


def detach_clip(
    source: Path | str,
    out_dir: Path | str,
    *,
    start: float,
    end: float,
    game_start: float,
    game_end: float,
    moves: str,
    orientation: str,
    description: str = "",
    source_url: str = "",
    creator: str = "",
    crop: str = "",
    fps: int = FPS,
    size: tuple[int, int] = (WIDTH, HEIGHT),
) -> Path:
    """Cut a muted board-position clip and detach the earlier full-game video as ground truth."""
    src = Path(source)
    out = Path(out_dir)
    if not src.is_file():
        raise FileNotFoundError(f"Source video not found: {src}")
    if start < 0 or end <= start:
        raise ValueError(f"Invalid board clip range: start={start}, end={end}")
    if game_start < 0 or game_end <= game_start:
        raise ValueError(f"Invalid game key range: game_start={game_start}, game_end={game_end}")
    if game_end > start:
        raise ValueError(
            f"Detached game_key ({game_start}..{game_end}) must end at or before board clip start ({start})"
        )
    if (end - start) * fps > MAX_FRAMES:
        raise ValueError(
            f"Board clip duration {end - start:.2f}s at {fps} fps exceeds MAX_FRAMES ({MAX_FRAMES})"
        )
    if not orientation.strip():
        raise ValueError("orientation must describe where White/Black and a1/h1 are")

    move_list, target_fen, captures = _validate_moves(moves)
    w, h = size

    tail_filters = []
    if crop:
        tail_filters.append(f"crop={crop}")
    tail_filters.extend(
        [
            f"fps={fps}:eof_action=pass",
            f"scale={w}:{h}:force_original_aspect_ratio=decrease",
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
        ]
    )
    tail_vf = ",".join(tail_filters)
    board_vf = f"trim=start={start:.3f}:end={end:.3f},setpts=PTS-STARTPTS,{tail_vf}"
    game_filters = []
    if crop:
        game_filters.append(f"crop={crop}")
    game_filters.extend(
        [
            "fps=4:eof_action=pass",
            f"scale={w}:{h}:force_original_aspect_ratio=decrease",
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
        ]
    )
    game_vf = (
        f"trim=start={game_start:.3f}:end={game_end:.3f},setpts=PTS-STARTPTS,"
        + ",".join(game_filters)
    )

    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        video_path = stage / "video.mp4"
        game_path = stage / "game_key.mp4"
        manifest_path = stage / "clip.json"

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(src),
                "-an",
                "-vf",
                board_vf,
                "-t",
                f"{end - start:.3f}",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "24",
                "-movflags",
                "+faststart",
                str(video_path),
            ],
            check=True,
        )
        if _audio_stream_count(video_path) != 0 or _video_stream_count(video_path) == 0:
            raise RuntimeError(f"Invalid muted board clip: {video_path}")
        _decode_frames(video_path, fps=fps, size=size)

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(src),
                "-an",
                "-vf",
                game_vf,
                "-t",
                f"{game_end - game_start:.3f}",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "30",
                "-movflags",
                "+faststart",
                str(game_path),
            ],
            check=True,
        )
        if _video_stream_count(game_path) == 0:
            raise RuntimeError(f"Invalid detached game_key clip: {game_path}")

        manifest = {
            "clip_id": out.name,
            "description": description or f"Real OTB chess position after {len(move_list)} plies",
            "orientation": orientation.strip(),
            "plies": len(move_list),
            "moves_each": len(move_list) // 2,
            "captures": captures,
            "target_fen": target_fen,
            "moves": move_list,
            "source_url": source_url,
            "creator": creator,
            "start_s": start,
            "end_s": end,
            "game_start_s": game_start,
            "game_end_s": game_end,
            "fps": fps,
            "width": w,
            "height": h,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        for staged in (video_path, game_path, manifest_path):
            os.replace(staged, out / staged.name)
    return out


def load_clips(clips_dir: Path | str = CLIPS_DIR) -> list[dict]:
    root = Path(clips_dir)
    if not root.is_dir():
        return []
    clips = []
    for manifest_path in sorted(root.glob("*/clip.json")):
        video = manifest_path.parent / "video.mp4"
        game_key = manifest_path.parent / "game_key.mp4"
        if not video.is_file() or not game_key.is_file():
            continue
        data = json.loads(manifest_path.read_text())
        data["video"] = video
        data["game_key"] = game_key
        clips.append(data)
    return clips


class RetroReal(gym.Env):
    """Real-video Chess Retrograde Analysis with detached full-game video answer keys.

    Observation: muted RGB frames of the settled physical chessboard, padded to
    ``(MAX_FRAMES, HEIGHT, WIDTH, 3)``; ``info["frames"]`` is the true frame count.
    Action: space-separated UCI moves from the starting position reaching the shown board.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": FPS}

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
        self.observation_space = spaces.Box(
            0, 255, (MAX_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8
        )
        self.action_space = spaces.Text(
            min_length=0, max_length=6 * LONGEST, charset="abcdefgh12345678qrn "
        )
        self._clip: dict | None = None
        self._video = np.zeros((MAX_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
        self._frame_count = 0
        self.verdict: dict = {}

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

        frames = _decode_frames(clip["video"], fps=clip.get("fps", FPS))
        self._clip = clip
        self._frame_count = len(frames)
        self._video = np.zeros((MAX_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
        self._video[: self._frame_count] = frames
        self.verdict = {}

        plies = clip["plies"]
        white_moves = (plies + 1) // 2
        black_moves = plies // 2
        side_to_move = "White" if plies % 2 == 0 else "Black"
        rules = RULES_TEMPLATE.format(
            white_moves=white_moves,
            black_moves=black_moves,
            plies=plies,
            side_to_move=side_to_move,
            orientation=clip["orientation"],
        )
        info = {
            "clip_id": clip["clip_id"],
            "description": clip["description"],
            "orientation": clip["orientation"],
            "plies": clip["plies"],
            "moves_each": clip["moves_each"],
            "captures": clip["captures"],
            "frames": self._frame_count,
            "fps": clip.get("fps", FPS),
            "rules": rules,
            "source_url": clip.get("source_url", ""),
            "creator": clip.get("creator", ""),
        }
        return self._video, info

    def step(self, action):
        if self._clip is None or self.verdict:
            raise RuntimeError("Call reset() before step(), and submit once per episode")
        if not isinstance(action, str):
            raise TypeError("Submit moves as a space-separated UCI string")
        won, reason, played = grade(self._clip["target_fen"], self._clip["plies"], action)
        self.verdict = {
            "clip_id": self._clip["clip_id"],
            "success": won,
            "reason": reason,
            "played": played,
            "plies": self._clip["plies"],
        }
        return self._video, float(won), True, False, dict(self.verdict)

    def render(self):
        if self._frame_count == 0:
            return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        return self._video[self._frame_count // 2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut and detach real-video Chess Retro clips.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("detach", help="Detach board clip and earlier game_key video.")
    p.add_argument("source", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    p.add_argument("--game-start", type=float, required=True)
    p.add_argument("--game-end", type=float, required=True)
    p.add_argument("--moves", required=True)
    p.add_argument("--orientation", required=True)
    p.add_argument("--description", default="")
    p.add_argument("--source-url", default="")
    p.add_argument("--creator", default="")
    p.add_argument("--crop", default="")
    args = parser.parse_args()
    out = detach_clip(
        args.source,
        args.out_dir,
        start=args.start,
        end=args.end,
        game_start=args.game_start,
        game_end=args.game_end,
        moves=args.moves,
        orientation=args.orientation,
        description=args.description,
        source_url=args.source_url,
        creator=args.creator,
        crop=args.crop,
    )
    print(f"Detached {out}")


if __name__ == "__main__":
    main()
