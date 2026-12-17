"""The preview scripts draw what the simulator recorded, without calling a model."""

import json
import sys

from PIL import Image
from test_keysound import write_take

from worlds.backwards import preview as backwards
from worlds.keysound import LETTERS
from worlds.keysound import preview as keysound


def frames(path):
    with Image.open(path) as gif:
        return gif.n_frames, gif.size


def test_keysound_preview_marks_each_shown_key_and_stops_before_the_next(
    tmp_path, monkeypatch
):
    write_take(
        tmp_path, {"calibration": (LETTERS + " ") * 3, "sentences": "thequickfox"}
    )
    _, _, clicks, answer = keysound.heard(tmp_path, 5)
    assert "".join(key for _, key in answer) == "thequ"
    assert [(heard, true) for _, heard, true in clicks] == [(k, k) for k in "thequ"]

    output = tmp_path / "preview.gif"
    monkeypatch.setattr(
        sys, "argv", ["preview", str(tmp_path), "--keys", "5", "--output", str(output)]
    )
    keysound.main()
    count, size = frames(output)
    assert count > 10 and size == (keysound.W, keysound.H)


def test_backwards_preview_shows_the_saved_grade_without_running_the_program(
    tmp_path, monkeypatch
):
    trap = tmp_path / "ran"
    program = f"open({str(trap)!r}, 'w')\ndef solve(a):\n    return a\n"
    run = {"task": "merge-intervals", "mode": "reversed", "worker": "fable"}
    run |= {"program": program[::-1], "passed": 7, "tests": 9}
    forward = run | {"mode": "forward", "passed": 0}
    runs = tmp_path / "runs.jsonl"
    runs.write_text(json.dumps(forward) + "\n" + json.dumps(run) + "\n")
    output = tmp_path / "preview.gif"
    drawn = []
    draw = backwards.frame
    monkeypatch.setattr(
        backwards, "frame", lambda *args: drawn.append(args) or draw(*args)
    )
    monkeypatch.setattr(
        sys, "argv", ["preview", "--runs", str(runs), "--output", str(output)]
    )
    backwards.main()

    assert not trap.exists()
    assert drawn[-1][1] == program[::-1]
    assert drawn[-1][4] == [True] * 7 + [False] * 2
    assert frames(output)[0] > 10
