"""FastAPI server for the interactive 3D cab-view Dockyard player."""

from collections import OrderedDict
from dataclasses import dataclass, field
from mimetypes import add_type
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Literal
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from truckpark.physics import CASES, ENTRANCE, REAR, reference
from truckpark.tool import image_url

from . import Dockyard3DEnv, drive_to_controls
from .scene import CAMERAS, NEAR, SURFACES

WEB = Path(__file__).resolve().parent / "web"
app = FastAPI(title="Dockyard 3D")
MUTEX = Lock()
SESSIONS: OrderedDict[str, "Session"] = OrderedDict()


class Start(BaseModel):
    case: str = "straight"
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    steer_deg: float = Field(ge=-32, le=32)
    speed_mps: float | None = Field(default=None, ge=-2, le=2)
    gear: Literal["R", "D"] | None = None
    gas: float | None = Field(default=None, ge=0, le=1)
    brake: float | None = Field(default=None, ge=0, le=1)
    seconds: float = Field(ge=0.2, le=2)
    revision: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_mode(self):
        has_controls = any(v is not None for v in (self.gear, self.gas, self.brake))
        if has_controls:
            if None in (self.gear, self.gas, self.brake):
                raise ValueError("gear, gas, and brake must all be provided together")
            if self.speed_mps is not None:
                raise ValueError("Provide either gear/gas/brake or speed_mps, not both")
        elif self.speed_mps is None:
            raise ValueError("Provide gear/gas/brake or speed_mps")
        return self


@dataclass
class Session:
    env: Dockyard3DEnv
    seed: int
    lock: Lock = field(default_factory=Lock)
    used: float = field(default_factory=monotonic)
    last_command: Command | None = None
    last_result: dict | None = None
    history: list[dict] = field(default_factory=list)


def _packet(frame, info, pose, trace=None):
    return {
        "image": image_url(frame),
        "pose": pose,
        "trace": trace if trace is not None else [pose],
        **info,
    }


@app.get("/api/scene")
def scene():
    return {
        "cameras": CAMERAS,
        "surfaces": SURFACES,
        "near": NEAR,
        "entrance": ENTRANCE,
        "rear": REAR,
    }


@app.post("/api/episodes")
def start(req: Start):
    if req.case not in CASES:
        raise HTTPException(422, "Unknown scenario")
    env = Dockyard3DEnv()
    frame, info = env.reset(seed=req.seed, options={"case": req.case})
    key = uuid4().hex
    with MUTEX:
        while SESSIONS and (
            len(SESSIONS) >= 64
            or monotonic() - next(iter(SESSIONS.values())).used > 3600
        ):
            SESSIONS.popitem(last=False)
        SESSIONS[key] = Session(env, req.seed)
    return {"id": key, **_packet(frame, info, env.pose_dict())}


def _get_session(key: str) -> Session:
    with MUTEX:
        session = SESSIONS.get(key)
        if session is None:
            raise HTTPException(404, "Episode expired. Start a new run.")
        session.used = monotonic()
        SESSIONS.move_to_end(key)
        return session


@app.get("/api/episodes/{key}")
def current(key: str, response: Response):
    session = _get_session(key)
    response.headers["Cache-Control"] = "no-store"
    with session.lock:
        state = session.last_result or _packet(
            session.env.render(), session.env.info(), session.env.pose_dict()
        )
        return {
            "id": key,
            "case": session.env.case,
            "seed": session.seed,
            "history": list(session.history),
            **state,
        }


@app.post("/api/episodes/{key}/drive")
def move(key: str, req: Command):
    session = _get_session(key)
    with session.lock:
        if session.last_command == req:
            return session.last_result
        if req.revision != session.env.calls or session.env.done:
            raise HTTPException(
                409, "Episode has changed or finished. Reset to start over."
            )
        args = req.model_dump(exclude={"revision"}, exclude_none=True)
        action = (
            args
            if "gear" in args
            else [args["steer_deg"], args["speed_mps"], args["seconds"]]
        )
        frame, _, _, _, info, trace = session.env.step_with_trace(action)
        session.last_command = req
        session.last_result = _packet(frame, info, session.env.pose_dict(), trace)
        session.history.append(
            {
                "action": drive_to_controls(args, default_gear=session.env.gear),
                "calls": info["calls"],
                "reason": info["reason"],
            }
        )
        return session.last_result


@app.get("/api/replays/{case}/{seed}")
def replays(case: str, seed: int):
    if case not in CASES or not 0 <= seed < 2**32:
        raise HTTPException(422, "Unknown scenario or seed")
    actions = reference(case, np.random.default_rng(seed))
    ref = {
        "name": "Reference driver",
        "case": case,
        "seed": seed,
        "actions": [
            dict(zip(("steer_deg", "speed_mps", "seconds"), a)) for a in actions
        ],
    }
    return {"reference": ref}


add_type("image/webp", ".webp")
app.mount("/", StaticFiles(directory=WEB, html=True), name="web")


def main():
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8175)
