"""Standalone FastAPI web player for Whim/PokerShowdown-v0.

Streams real masked pre-showdown broadcast MP4 clips (with RFID hole cards,
equity bars, outs, and audio removed) and switches to the unmasked showdown
reveal clip on prediction, while tracking a chronological Table History across
consecutive hands of the same match.

Run with:
    uv run --all-extras uvicorn worlds.poker.server:app --port 8000
"""

import base64
import io
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from . import PokerShowdown
from .hands import BUILTIN_DATASET_DIR, HANDS, Hand, load_dataset
from .render import render_hand

WEB_DIR = Path(__file__).parent / "web"

app = FastAPI(title="Poker Showdown — Real Broadcast Player")


def _dataset_root() -> Path:
    dataset = os.environ.get("POKER_DATASET")
    return Path(dataset).resolve() if dataset else BUILTIN_DATASET_DIR.resolve()


def _load_hands() -> tuple[Hand, ...]:
    dataset = os.environ.get("POKER_DATASET")
    return load_dataset(dataset) if dataset else HANDS


def _to_data_url(frame) -> str:
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _find_hand(hands: tuple[Hand, ...], hand_id: str) -> Hand:
    for h in hands:
        if h.id == hand_id:
            return h
    raise HTTPException(status_code=404, detail=f"Unknown hand_id: {hand_id}")


class Prediction(BaseModel):
    hand_id: str
    guess: int | None = None


@app.get("/media/{kind}/{hand_id}")
def get_media(kind: str, hand_id: str):
    """Serve masked or revealed broadcast video/image files with Range support."""
    hands = _load_hands()
    hand = _find_hand(hands, hand_id)
    mapping = {
        "masked_video": (hand.masked_video, "video/mp4"),
        "revealed_video": (hand.revealed_video, "video/mp4"),
        "masked_image": (hand.masked_image, "image/jpeg"),
        "revealed_image": (hand.revealed_image, "image/jpeg"),
    }
    if kind not in mapping:
        raise HTTPException(status_code=404, detail=f"Unknown media kind: {kind}")
    path, media_type = mapping[kind]
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail=f"Media not available: {kind}")
    resolved = path.resolve()
    if not resolved.is_relative_to(_dataset_root()):
        raise HTTPException(status_code=403, detail="Media path outside dataset root")
    return FileResponse(resolved, media_type=media_type)


@app.get("/hands")
def list_hands():
    """Return spoiler-free chronological hand list for the current match."""
    hands = _load_hands()
    first = hands[0]
    return {
        "session_id": first.session_id,
        "session_title": first.session_title or first.event,
        "source_url": first.source_url,
        "hands": [
            {
                "index": idx,
                "id": h.id,
                "session_id": h.session_id,
                "title": h.title,
                "event": h.event,
                "stakes": h.stakes,
                "pot": h.pot,
                "board": list(h.board),
                "players": [
                    {
                        "index": i,
                        "name": p.name,
                        "position": p.position,
                        "stack": p.stack,
                        "status": p.status,
                    }
                    for i, p in enumerate(h.players)
                ],
                "has_video": bool(h.masked_video and h.masked_video.exists()),
            }
            for idx, h in enumerate(hands)
        ],
    }


@app.post("/hand")
def play_hand(req: Prediction):
    """Fetch a masked hand or grade a prediction and reveal the showdown."""
    hands = _load_hands()
    hand = _find_hand(hands, req.hand_id)

    if req.guess is None:
        has_video = bool(hand.masked_video and hand.masked_video.exists())
        return {
            "hand_id": hand.id,
            "title": hand.title,
            "event": hand.event,
            "stakes": hand.stakes,
            "pot": hand.pot,
            "board": list(hand.board),
            "actions": dict(hand.actions),
            "commentary": hand.commentary,
            "source_url": hand.source_url,
            "players": [
                {
                    "index": i,
                    "name": p.name,
                    "position": p.position,
                    "stack": p.stack,
                    "status": p.status,
                }
                for i, p in enumerate(hand.players)
            ],
            "video_url": f"/media/masked_video/{hand.id}" if has_video else None,
            "image": (
                f"/media/masked_image/{hand.id}"
                if hand.masked_image and hand.masked_image.exists()
                else _to_data_url(render_hand(hand, reveal=False))
            ),
            "revealed": False,
        }

    if req.guess not in (0, 1):
        raise HTTPException(status_code=400, detail="guess must be 0 or 1")

    env = PokerShowdown(hands=hands)
    env.reset(options={"hand_id": hand.id})
    obs, reward, _term, _trunc, info = env.step(req.guess)
    env.close()

    has_reveal_video = bool(hand.revealed_video and hand.revealed_video.exists())
    return {
        "hand_id": hand.id,
        "title": hand.title,
        "pot": hand.pot,
        "board": list(hand.board),
        "players": [
            {
                "index": i,
                "name": p.name,
                "position": p.position,
                "stack": p.stack,
                "hole_cards": list(p.hole_cards),
            }
            for i, p in enumerate(hand.players)
        ],
        "video_url": (f"/media/revealed_video/{hand.id}" if has_reveal_video else None),
        "image": (
            f"/media/revealed_image/{hand.id}"
            if hand.revealed_image and hand.revealed_image.exists()
            else _to_data_url(obs)
        ),
        "revealed": True,
        "reward": reward,
        "correct": info["correct"],
        "predicted": info["predicted"],
        "predicted_name": info["predicted_name"],
        "winner": info["winner"],
        "winner_name": info["winner_name"],
        "hole_cards": info["hole_cards"],
        "hand_ranks": info["hand_ranks"],
        "explanation": info["explanation"],
        "source_url": hand.source_url,
    }


app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
