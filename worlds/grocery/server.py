"""Browser adapter for replayable, one-decision checkout episodes."""

import json
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from truckpark.tool import image_url
from worlds.player_styles import router as player_styles

from . import LANES, GroceryCheckout, selection

WEB = Path(__file__).with_name("web")
app = FastAPI()
LaneNumber = Annotated[int, Field(ge=1, le=LANES, strict=True)]


class Choice(BaseModel):
    eligible_lanes: list[LaneNumber] = Field(max_length=LANES)
    join_lane: LaneNumber


class Board(BaseModel):
    case: Literal["cash-cart", "card-basket"]
    seed: int = Field(ge=0, le=2**32 - 1)
    choice: Choice | None = None


@app.post("/board")
def board(req: Board):
    env = GroceryCheckout()
    frame, _ = env.reset(seed=req.seed, options={"case": req.case})
    if req.choice is None:
        return {"image": image_url(frame)}
    try:
        action = selection(req.choice.eligible_lanes, req.choice.join_lane)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    frame, reward, _, _, info = env.step(action)
    return {"image": image_url(frame), "score": int(reward), **info}


@app.get("/recordings")
def recordings():
    return json.loads((WEB / "recordings.json").read_text())


app.include_router(player_styles)
app.mount("/", StaticFiles(directory=WEB, html=True))
