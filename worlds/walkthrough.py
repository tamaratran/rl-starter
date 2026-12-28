"""Render observations on the host with the same Three.js scenes as the site."""

import atexit
import base64
import json
import subprocess
import threading
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from PIL import Image

# VM runs and their replays opt in before loading a task. Historical runs and
# direct simulator callers can still reproduce the original Python views.
enabled = False


class Renderer:
    """Serialize frame requests through one Chrome process across parallel views."""

    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.picture = lru_cache(maxsize=128)(self._picture)
        atexit.register(self.close)

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                # Chrome may already be closed while Vite still holds the event loop.
                self.process.kill()
                self.process.wait()
            self.process.stdout.close()
            self.process = None

    def _picture(self, request):
        with self.lock:
            if self.process is None:
                self.process = subprocess.Popen(
                    ["node", "scripts/observation.mjs"],
                    cwd=Path(__file__).resolve().parents[1] / "site",
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            self.process.stdin.write(request + b"\n")
            self.process.stdin.flush()
            data = self.process.stdout.readline()
            if not data:
                self.close()
                raise RuntimeError(
                    "Walkthrough renderer stopped. Check Chrome and run npm ci in site/."
                )
            return base64.b64decode(data)


renderer = Renderer()


def render(world, *, width, height, position, **view):
    """Draw a task camera in Three.js coordinates. Return a PIL RGB image."""
    request = dict(world=world, width=width, height=height, position=position, **view)
    png = renderer.picture(json.dumps(request, default=float, allow_nan=False).encode())
    with Image.open(BytesIO(png)) as image:
        return image.convert("RGB")
