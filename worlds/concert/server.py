"""Standalone browser player for the concert floor."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from truckpark.tool import image_url
from worlds.player_styles import router as player_styles

from . import MOVES, replay
from .train import episode

app = FastAPI(title="Concert")
WEB = Path(__file__).with_name("web")
Seed = Annotated[int, Field(ge=0, le=2**32 - 1, strict=True)]
Action = Annotated[int, Field(ge=0, lt=len(MOVES), strict=True)]


class Run(BaseModel):
    seed: Seed
    actions: list[Action] = Field(max_length=24)


@app.post("/floor")
def floor(run: Run):
    try:
        frame, info = replay(run.seed, run.actions)
    except RuntimeError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"image": image_url(frame), **info}


@lru_cache
def checkpoint():
    return np.load(Path(__file__).with_name("q.npy"), allow_pickle=False)


@app.get("/policy")
def policy(seed: Annotated[int, Field(ge=0, le=2**32 - 1)]):
    actions, _ = episode(checkpoint(), seed, np.random.default_rng(seed))
    return {"actions": actions}


app.include_router(player_styles)
app.mount("/", StaticFiles(directory=WEB, html=True))
