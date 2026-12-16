"""Serve the environment directory and mount each browser player at its own URL."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from truckpark.server import app as dockyard

from .cameraman.server import app as cameraman
from .dockyard3d.server import app as dockyard3d
from .grocery.server import app as grocery

app = FastAPI(title="Whimsical RL")
app.mount("/dockyard", dockyard)
app.mount("/dockyard3d", dockyard3d)
app.mount("/grocery", grocery)
app.mount("/cameraman", cameraman)
app.mount("/", StaticFiles(directory=Path(__file__).with_name("web"), html=True))


def main():
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
