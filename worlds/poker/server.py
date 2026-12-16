"""Stateless browser player for masked poker showdown hands."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from truckpark.tool import image_url
from worlds.player_styles import router as player_styles

from . import PokerShowdown

WEB = Path(__file__).with_name("web")
app = FastAPI()


class Prediction(BaseModel):
    hand_id: str
    guess: int | None = Field(default=None, ge=0, le=1)


@app.get("/hands")
def list_hands():
    env = PokerShowdown()
    return [
        {
            "id": h.id,
            "title": h.title,
            "event": h.event,
            "stakes": h.stakes,
            "pot": h.pot,
            "players": [
                {"seat": i, "name": p.name, "position": p.position}
                for i, p in enumerate(h.players)
            ],
        }
        for h in env.hands
    ]


@app.post("/hand")
def play_hand(req: Prediction):
    env = PokerShowdown()
    try:
        frame, info = env.reset(seed=0, options={"hand": req.hand_id})
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc

    if req.guess is None:
        return {"image": image_url(frame), "revealed": False, **info}

    reveal_frame, reward, _, _, verdict = env.step(req.guess)
    return {
        "image": image_url(reveal_frame),
        "revealed": True,
        "players": info["players"],
        "score": int(reward),
        **verdict,
    }


app.include_router(player_styles)
app.mount("/", StaticFiles(directory=WEB, html=True))
