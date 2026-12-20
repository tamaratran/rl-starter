"""Tests for real-video True Retro Chess with detached full-game video answer keys."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.retro.real import (
    CLIPS_DIR,
    HEIGHT,
    MAX_FRAMES,
    WIDTH,
    RetroReal,
    _audio_stream_count,
    _video_stream_count,
    detach_clip,
    load_clips,
)


def test_bundled_clips_have_detached_game_keys_and_muted_board_videos():
    clips = load_clips(CLIPS_DIR)
    assert len(clips) == 6
    for clip in clips:
        assert clip["video"].is_file()
        assert clip["game_key"].is_file()
        assert _audio_stream_count(clip["video"]) == 0
        assert _video_stream_count(clip["video"]) >= 1
        assert _video_stream_count(clip["game_key"]) >= 1
        assert clip["game_end_s"] <= clip["start_s"]
        board = chess.Board()
        for tok in clip["moves"]:
            mv = chess.Move.from_uci(tok)
            assert mv in board.legal_moves
            board.push(mv)
        assert board.board_fen() == clip["target_fen"]
        assert len(clip["moves"]) == clip["plies"]
        assert 32 - len(board.piece_map()) == clip["captures"]


def test_env_hides_answer_key_and_grades_exact_and_alternate_legal_games():
    env = gym.make("Whim/RetroReal-v0").unwrapped
    clips = load_clips(CLIPS_DIR)
    for idx, clip in enumerate(clips):
        obs, info = env.reset(seed=idx, options={"clip_index": idx})
        assert obs.shape == (MAX_FRAMES, HEIGHT, WIDTH, 3)
        assert obs.dtype == np.uint8
        assert 1 <= info["frames"] <= MAX_FRAMES
        assert "target_fen" not in info
        assert "moves" not in info
        assert "game_key" not in info
        assert info["plies"] == clip["plies"]
        assert info["captures"] == clip["captures"]

        # Exact recorded game wins.
        _, reward, terminated, truncated, verdict = env.step(" ".join(clip["moves"]))
        assert reward == 1.0
        assert terminated and not truncated
        assert verdict["success"] is True

    # Transposition (different legal move order reaching the exact same board) also wins!
    env.reset(seed=0, options={"clip_id": "01_carlsen_vidit_7ply"})
    alt = "e2e4 e7e5 f1c4 b8c6 g1f3 f8c5 d2d4"
    _, reward, _, _, verdict = env.step(alt)
    assert reward == 1.0
    assert verdict["success"] is True

    # Wrong position loses.
    env.reset(seed=0, options={"clip_id": "01_carlsen_vidit_7ply"})
    wrong = "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 d2d3"
    _, reward, _, _, verdict = env.step(wrong)
    assert reward == 0.0
    assert verdict["success"] is False

    # Illegal move loses.
    env.reset(seed=0, options={"clip_id": "01_carlsen_vidit_7ply"})
    _, reward, _, _, verdict = env.step("e2e5 e7e5 g1f3 b8c6 f1c4 f8c5 d2d4")
    assert reward == 0.0
    assert verdict["success"] is False


def test_detach_clip_rejects_overlapping_game_key_and_invalid_moves(tmp_path: Path):
    sample = load_clips(CLIPS_DIR)[0]["game_key"]
    with pytest.raises(ValueError, match="must end at or before"):
        detach_clip(
            sample,
            tmp_path / "bad_overlap",
            start=1.0,
            end=2.0,
            game_start=0.0,
            game_end=1.5,
            moves="e2e4 e7e5",
            orientation="White left, Black right",
        )
    with pytest.raises(ValueError, match="Illegal move"):
        detach_clip(
            sample,
            tmp_path / "bad_move",
            start=1.0,
            end=2.0,
            game_start=0.0,
            game_end=1.0,
            moves="e2e5 e7e5",
            orientation="White left, Black right",
        )
    with pytest.raises(ValueError, match="MAX_FRAMES"):
        detach_clip(
            sample,
            tmp_path / "too_long",
            start=1.0,
            end=20.0,
            game_start=0.0,
            game_end=1.0,
            moves="e2e4 e7e5",
            orientation="White left, Black right",
        )


def test_detach_clip_preserves_existing_clip_on_failure(tmp_path: Path):
    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "clip.json"
    marker.write_text(json.dumps({"clip_id": "keep"}))
    with pytest.raises(FileNotFoundError):
        detach_clip(
            tmp_path / "missing.mp4",
            existing,
            start=1.0,
            end=2.0,
            game_start=0.0,
            game_end=1.0,
            moves="e2e4 e7e5",
            orientation="White left, Black right",
        )
    assert json.loads(marker.read_text()) == {"clip_id": "keep"}


def test_render_returns_rgb_frame():
    env = RetroReal(render_mode="rgb_array")
    env.reset(seed=0, options={"clip_index": 0})
    frame = env.render()
    assert frame.shape == (HEIGHT, WIDTH, 3)
    assert frame.dtype == np.uint8
