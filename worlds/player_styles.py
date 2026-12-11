"""Serve the shared player CSS at each standalone player's own origin."""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter()


@router.get("/worlds.css", include_in_schema=False)
def stylesheet():
    return FileResponse(
        Path(__file__).with_name("web") / "worlds.css", media_type="text/css"
    )
