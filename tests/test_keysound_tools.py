"""The recorder stores only well-formed takes, and both take builders feed the environment."""

import json
import subprocess
import threading
import urllib.error
import urllib.request
import wave
from http.server import ThreadingHTTPServer

import gymnasium as gym
import numpy as np
import pytest
from test_keysound import RATE, click

import worlds  # noqa: F401
from worlds.keysound import LETTERS, load, public, record
from worlds.keysound.listener import attempt


def save(path, audio):
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


@pytest.fixture
def post(tmp_path, monkeypatch):
    monkeypatch.setattr(record, "TAKES", tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), record.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def send(path, body=b""):
        url = f"http://127.0.0.1:{server.server_port}{path}"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, body)) as reply:
                return reply.status, json.loads(reply.read())
        except urllib.error.HTTPError as error:
            return error.code, {}

    yield send
    server.shutdown()
    server.server_close()


def test_recorder_serves_the_page(post, tmp_path):
    port = post.__closure__[0].cell_contents.server_port
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as reply:
        assert b"<html" in reply.read().lower()


def test_recorder_stores_a_take_the_environment_can_play(post, tmp_path):
    _, made = post("/takes")
    take = made["take"]
    typed = "the fox"
    events, sound, at = [], np.zeros(RATE // 2), 0.5
    for part, text in (("calibration", (LETTERS + " ") * 3), ("sentences", typed)):
        for key in text:
            events.append({"t": at * 1000, "type": "keydown", "key": key, "part": part})
            sound = np.concatenate([sound, click(key), np.zeros(int(0.17 * RATE))])
            at += 0.2
    sound += np.random.default_rng(0).normal(0, 0.002, len(sound))
    save(tmp_path / "raw.wav", sound)
    command = ["ffmpeg", "-loglevel", "error", "-i", str(tmp_path / "raw.wav")]
    command += ["-c:a", "libopus", "-b:a", "128k", str(tmp_path / "raw.webm")]
    subprocess.run(command, check=True)

    keys = json.dumps({"events": events}).encode()
    assert post(f"/takes/{take}/keys/keys.json", keys)[0] == 200
    upload = (tmp_path / "raw.webm").read_bytes()
    status, saved = post(f"/takes/{take}/audio/audio.webm", upload)
    assert (status, saved["bytes"]) == (200, len(upload))

    _, rate, presses = load(tmp_path / take)
    assert rate == 48000 and len(presses["sentences"]) == len(typed)
    env = gym.make("Whim/Keysound-v0", take=tmp_path / take).unwrapped
    guess, result = attempt(env, 0, {})
    assert guess == typed and result["success"]


def test_recorder_refuses_unknown_takes_names_and_empty_uploads(post, tmp_path):
    take = post("/takes")[1]["take"]
    outside = tmp_path.parent / "keys.json"
    assert post("/takes/..%2F/keys/keys.json", b"{}")[0] == 404
    assert post("/takes/../keys/keys.json", b"{}")[0] == 404
    assert post("/takes/20260101-000000-abcdef/keys/keys.json", b"{}")[0] == 404
    assert post(f"/takes/{take}/notes/keys.json", b"{}")[0] == 404
    assert post(f"/takes/{take}/keys/audio.wav", b"{}")[0] == 400
    assert post(f"/takes/{take}/audio/audio.exe", b"x")[0] == 400
    assert post(f"/takes/{take}/keys/keys.json")[0] == 400
    assert post("/elsewhere", b"{}")[0] == 404
    assert list((tmp_path / take).iterdir()) == [] and not outside.exists()


def test_public_recordings_become_a_take_with_held_out_presses(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    gap = np.zeros(int(0.37 * RATE))
    for key in LETTERS:
        presses = np.concatenate([np.concatenate([click(key), gap])] * public.PRESSES)
        save(source / f"{key.upper()}.wav", np.concatenate([gap, presses]))
    public.build(source, tmp_path / "take")

    _, rate, presses = load(tmp_path / "take")
    assert rate == public.RATE
    assert len(presses["calibration"]) == public.LABELLED * len(LETTERS)
    assert "".join(key for _, key in presses["sentences"]) == public.PANGRAM
    assert len(presses["random"]) == 70
    env = gym.make("Whim/Keysound-v0", take=tmp_path / "take").unwrapped
    _, result = attempt(env, 0, {"part": "random"})
    assert result["success"]
