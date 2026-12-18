"""Stateless browser player; replay the seed and turns on each request."""

from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from truckpark.tool import image_url
from worlds.player_styles import router as player_styles

from . import LIMIT, MAX_DEPTH, replay
from .geometry import MOVES, Move
from .movie import solid
from .scene import read_stickers
from .train import checkpoint, episode

app = FastAPI(title="Pyraminx")


class Attempt(BaseModel):
    seed: Annotated[int, Field(strict=True, ge=0, lt=2**32)]
    depth: Annotated[int, Field(strict=True, ge=1, le=MAX_DEPTH)] = 3
    moves: list[Move] = Field(default_factory=list, max_length=LIMIT)


@app.post("/board")
def board(attempt: Attempt):
    try:
        image, info = replay(
            attempt.seed, attempt.depth, [MOVES.index(m) for m in attempt.moves]
        )
    except RuntimeError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {
        "image": image_url(image),
        "solid": image_url(np.asarray(solid(read_stickers(image), size=(360, 322)))),
        **info,
    }


@app.get("/policy")
def policy(
    seed: Annotated[int, Field(ge=0, lt=2**32)],
    depth: Annotated[int, Field(ge=1, le=MAX_DEPTH)] = 3,
):
    actions, _ = episode(checkpoint(), seed, depth, np.random.default_rng(seed))
    return {"moves": [MOVES[i] for i in actions]}


app.include_router(player_styles)
app.mount("/", StaticFiles(directory=Path(__file__).with_name("web"), html=True))
