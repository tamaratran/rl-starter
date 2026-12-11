"""Stateless browser player. Every take is reconstructed from its six camera settings."""

from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from truckpark.tool import image_url
from worlds.player_styles import router as player_styles

from . import Cameraman
from .scene import CUTS, FPS, SHOTS, render_camera
from .video import encode_take

app = FastAPI()
WEB = Path(__file__).with_name("web")


class Camera(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    pan: float = Field(ge=-0.75, le=5.75)
    tilt: float = Field(ge=-0.35, le=0.35)
    zoom: float = Field(ge=0.55, le=1.65)

    def settings(self):
        return np.array([self.pan, self.tilt, self.zoom])


class Take(BaseModel):
    actions: list[Camera] = Field(max_length=SHOTS)
    camera: Camera | None = None


@app.post("/view")
def view(take: Take):
    env = Cameraman()
    env.reset(seed=42)
    info = {}
    for action in take.actions:
        _, _, _, _, info = env.step(action.settings())
    done = env.shot == SHOTS
    camera = env.camera if take.camera is None or done else take.camera.settings()
    frame = min(CUTS[env.shot], CUTS[-1] - 1)
    return {
        "image": image_url(np.asarray(render_camera(frame, camera))),
        "time": frame / FPS,
        "shot": env.shot,
        "total": SHOTS,
        "done": done,
        "camera": camera.tolist(),
        "verdict": info if done else None,
    }


@app.post("/movie")
def movie(take: Take):
    if len(take.actions) != SHOTS:
        raise HTTPException(422, "Record all six shots first")
    return Response(
        encode_take([a.settings() for a in take.actions]), media_type="video/mp4"
    )


app.include_router(player_styles)
app.mount("/", StaticFiles(directory=WEB, html=True))
