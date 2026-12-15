"""Serve the typing recorder and store each take's audio and key log.

Run `python -m worlds.keysound.record`, open the page, and type the prompted text.
Only keys typed in the page's box are logged.
"""

import json
import re
import secrets
import shutil
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).with_name("web")
TAKES = Path("recordings/keysound")
LIMIT = 80 * 1024 * 1024
KINDS = {
    "audio": re.compile(r"audio\.(webm|mp4|ogg)"),
    "keys": re.compile(r"keys\.json"),
}


def convert(source):
    """Write the 48 kHz mono WAV that the environment reads."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()
    command = [ffmpeg, "-y", "-loglevel", "error", "-i", str(source)]
    command += [
        "-ac",
        "1",
        "-ar",
        "48000",
        "-c:a",
        "pcm_s16le",
        str(source.with_name("audio.wav")),
    ]
    subprocess.run(command, check=False)


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0] == "/":
            self.reply(
                200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8"
            )
        else:
            self.reply(404, b"{}")

    def do_POST(self):
        parts = self.path.strip("/").split("/")
        size = int(self.headers.get("Content-Length") or 0)
        if parts == ["takes"]:
            take = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
            (TAKES / take).mkdir(parents=True)
            return self.reply(200, json.dumps({"take": take}).encode())
        if len(parts) != 4 or parts[0] != "takes" or parts[2] not in KINDS:
            return self.reply(404, b"{}")
        _, take, kind, name = parts
        folder = TAKES / take
        if not re.fullmatch(r"[0-9a-f-]+", take) or not folder.is_dir():
            return self.reply(404, b"{}")
        if not KINDS[kind].fullmatch(name) or not 0 < size <= LIMIT:
            return self.reply(400, b"{}")
        (folder / name).write_bytes(self.rfile.read(size))
        if kind == "audio":
            convert(folder / name)
        self.reply(200, json.dumps({"saved": name, "bytes": size}).encode())

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
