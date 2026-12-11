import json
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .env import DockyardEnv
from .physics import CASES
from .tool import drive, image_url

WEB = Path(__file__).resolve().parent / "web"
app = FastAPI(title="Dockyard")
MUTEX = Lock()
SESSIONS = OrderedDict()


class Start(BaseModel):
    case: str = "straight"
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    steer_deg: float = Field(ge=-32, le=32)
    speed_mps: float = Field(ge=-2, le=2)
    seconds: float = Field(ge=0.2, le=2)
    revision: int = Field(ge=0)


@dataclass
class Session:
    env: DockyardEnv
    seed: int
    lock: Lock = field(default_factory=Lock)
    used: float = field(default_factory=monotonic)
    last_command: Command | None = None
    last_result: dict | None = None
    history: list[dict] = field(default_factory=list)


def packet(frame, info):
    return {"image": image_url(frame), **info}


@app.post("/api/episodes")
def start(req: Start):
    if req.case not in CASES:
        raise HTTPException(422, "Unknown scenario")
    env = DockyardEnv()
    frame, info = env.reset(seed=req.seed, options={"case": req.case})
    key = uuid4().hex
    with MUTEX:
        while SESSIONS and (
            len(SESSIONS) >= 64
            or monotonic() - next(iter(SESSIONS.values())).used > 3600
        ):
            SESSIONS.popitem(last=False)
        SESSIONS[key] = Session(env, req.seed)
    return {"id": key, **packet(frame, info)}


def get_session(key: str):
    with MUTEX:
        session = SESSIONS.get(key)
        if session is None:
            raise HTTPException(404, "Episode expired. Start a new run.")
        session.used = monotonic()
        SESSIONS.move_to_end(key)
        return session


@app.get("/api/episodes/{key}")
def current(key: str, response: Response):
    session = get_session(key)
    response.headers["Cache-Control"] = "no-store"
    with session.lock:
        state = session.last_result or packet(session.env.render(), session.env.info())
        return {
            "id": key, "case": session.env.case, "seed": session.seed,
            "history": list(session.history), **state,
        }


@app.post("/api/episodes/{key}/drive")
def move(key: str, req: Command):
    session = get_session(key)
    with session.lock:
        if session.last_command == req:
            return session.last_result
        if req.revision != session.env.calls or session.env.done:
            raise HTTPException(
                409, "Episode has changed or finished. Reset to start over."
            )
        args = req.model_dump(exclude={"revision"})
        frame, _, _, _, info = drive(session.env, **args)
        session.last_command = req
        session.last_result = packet(frame, info)
        session.history.append({"action": args, "calls": info["calls"], "reason": info["reason"]})
        return session.last_result


@app.get("/api/replays/{case}/{seed}")
def replays(case: str, seed: int):
    if case not in CASES or not 0 <= seed < 2**32:
        raise HTTPException(422, "Unknown scenario or seed")
    import numpy as np

    from .physics import reference

    actions = reference(case, np.random.default_rng(seed))
    ref = {
        "name": "Reference driver",
        "case": case,
        "seed": seed,
        "actions": [
            dict(zip(("steer_deg", "speed_mps", "seconds"), a)) for a in actions
        ],
    }
    model_path = (
        WEB
        / {
            "straight": "agent-run.json",
            "angle": "agent-angle.json",
            "pullup": "agent-pullup.json",
        }[case]
    )
    model = json.loads(model_path.read_text()) if model_path.exists() else None
    learned = json.loads((WEB / "q-straight.json").read_text()) if case == "straight" else None
    return {"reference": ref, "model": model, "learned": learned}


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")


def main():
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
