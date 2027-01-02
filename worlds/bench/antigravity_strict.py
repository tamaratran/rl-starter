"""Answer one benchmark request with the Antigravity CLI, signed in to a Google AI plan.

Use it as a `command:` model, which sends the request as JSON on standard input:

python -m worlds.bench.extra "command:python -m worlds.bench.antigravity_strict gemini-helium-medium" --env cups

Antigravity cannot be run with its tools off, and it takes no pictures in the request: the model
sees a picture only by calling `read_file` on it. So this is not a tools-off harness. The pictures
are copied into an empty folder that is this call's alone, and the harness refuses to answer if
the model called anything except `read_file` on one of those pictures. The benchmark records no
tokens or cost for it.

Set ANTIGRAVITY_LOG to a file to keep each call's usage and tool calls, one JSON line each.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def events(text):
    found = []
    for row in text.splitlines():
        try:
            event = json.loads(row)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            found.append(event)
    return found


def calls(seen):
    """Every tool the model called, as (name, parameters)."""
    return [
        (step.get("tool_name"), step.get("tool_info", {}).get("parameters", {}))
        for step in (event.get("step_update", {}) for event in seen)
        if step.get("step_type") == "tool" and step.get("state") == "DONE"
    ]


def stray(used, pictures):
    """The first call that is not a read of one of this request's pictures, if any."""
    allowed = {str(Path(picture).resolve()) for picture in pictures}
    for name, parameters in used:
        path = parameters.get("Path")
        if name != "read_file" or not path or str(Path(path).resolve()) not in allowed:
            return name, parameters
    return None


def listed(slug):
    """Antigravity's own name for a model slug: gemini-neon-low is "Gemini Neon (Low)"."""
    family, _, level = slug.rpartition("-")
    levels = {"low": "Low", "medium": "Medium", "high": "High", "xhigh": "XHigh"}
    if " " in slug or level not in levels:
        return slug
    return f"{family.replace('-', ' ').title()} ({levels[level]})"


def main():
    request = json.load(sys.stdin)
    keys = ("GEMINI_API_KEY", "GOOGLE_API_KEY")  # the subscription, not a key
    quiet = {k: v for k, v in os.environ.items() if k not in keys}
    with tempfile.TemporaryDirectory() as folder:  # empty, and this call's alone
        pictures = []
        for number, image in enumerate(request["images"], 1):
            copy = Path(folder) / f"picture-{number}{Path(image).suffix}"
            shutil.copy(image, copy)
            pictures.append(copy)
        names = ", ".join(picture.name for picture in pictures)
        look = (
            f"The pictures are the files {names} in this folder, in order. Read each one once "
            "with read_file. Call no other tool and read no other file.\n\n"
            if pictures
            else "Call no tools.\n\n"
        )
        message = {
            "event": "user",
            "message": {
                "role": "user",
                "content": [{"type": "text", "text": look + request["prompt"]}],
            },
        }
        done = subprocess.run(
            [
                "agy",
                "--model",
                listed(sys.argv[1]),
                "--input-format",
                "stream-json",
                "--output-format",
                "stream-json",
                "--disable-slash-commands",
                "--no-server",
                "--sandbox",
                "--json-schema",
                json.dumps(request["schema"]),
                "-p=",
            ],
            input=json.dumps(message) + "\n",
            capture_output=True,
            text=True,
            env=quiet,
            cwd=folder,
            check=False,
        )
        seen = events(done.stdout)
        used = calls(seen)
        wrong = stray(used, pictures)
    result = next((e["result"] for e in seen if e.get("event") == "result"), {})
    if os.environ.get("ANTIGRAVITY_LOG"):
        keep = {"usage": result.get("usage"), "status": result.get("status")}
        keep["tools"] = [name for name, _ in used]
        with open(os.environ["ANTIGRAVITY_LOG"], "a") as file:
            file.write(json.dumps(keep) + "\n")
    if wrong:
        sys.exit(f"Antigravity called a tool it may not: {json.dumps(wrong)[:300]}")
    answer = result.get("structured_output")
    if result.get("status") != "SUCCESS" or not isinstance(answer, dict):
        sys.exit(f"Antigravity failed: {(done.stderr or done.stdout)[-300:]}")
    print(json.dumps(answer))


if __name__ == "__main__":
    main()
