"""Answer one benchmark request with Google Antigravity CLI, signed in to a Google AI subscription.

Use it as `antigravity:<model>` (or via `command:python -m worlds.bench.antigravity <model>`):

python -m worlds.bench antigravity:gemini-helium-medium --env marble --limit 1

Antigravity runs in the request's empty temp directory with shell, write, web, and MCP tools
denied via `--settings`, and must reply in the request's JSON schema. When images are present,
it inspects only the observation files placed in that directory via `view_file`.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SETTINGS = {
    "toolPermission": "request-review",
    "permissions": {
        "deny": [
            "command(*)",
            "unsandboxed(*)",
            "mcp(*)",
            "write_file(*)",
            "edit_file(*)",
            "web_fetch(*)",
            "web_search(*)",
        ]
    },
}


def build_prompt(request):
    images = [Path(p).name for p in (request.get("images") or [])]
    prompt = request["prompt"]
    if not images:
        return prompt
    listing = ", ".join(images)
    prefix = (
        f"Inspect the observation image file(s) in the current directory using view_file "
        f"in this exact order: {listing}. Do not run shell commands or access anything outside "
        f"this directory. Then answer the request below strictly in the required JSON schema.\n\n"
    )
    return prefix + prompt


def stream_message(text):
    return json.dumps(
        {
            "event": "user",
            "message": {"role": "user", "content": [{"type": "text", "text": text}]},
        }
    )


def main():
    request = json.load(sys.stdin)
    model = sys.argv[1]
    images = request.get("images") or []
    text = build_prompt(request)
    keys = (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    )  # use Google OAuth subscription, not API key
    quiet = {k: v for k, v in os.environ.items() if k not in keys}

    with tempfile.TemporaryDirectory() as fallback_dir:
        cwd = str(Path(images[0]).resolve().parent) if images else fallback_dir
        schema_path = Path(fallback_dir) / "schema.json"
        schema_path.write_text(json.dumps(request["schema"]))
        cmd = [
            "agy",
            "--model",
            model,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--disable-slash-commands",
            "--settings",
            json.dumps(SETTINGS),
            "--json-schema",
            str(schema_path),
            "--print=",
        ]
        done = subprocess.run(
            cmd,
            input=stream_message(text) + "\n",
            capture_output=True,
            text=True,
            env=quiet,
            cwd=cwd,
            check=False,
        )

    answer = {}
    usage = {}
    for row in done.stdout.splitlines():
        try:
            event = json.loads(row)
        except json.JSONDecodeError:
            continue
        if event.get("event") == "result":
            result = event.get("result") or {}
            if result.get("status") != "SUCCESS":
                err = result.get("error") or result.get("response") or done.stderr
                sys.exit(f"Antigravity failed: {str(err)[:300]}")
            structured = result.get("structured_output")
            if isinstance(structured, dict):
                answer = structured
            elif result.get("response"):
                try:
                    parsed = json.loads(result["response"])
                    if isinstance(parsed, dict):
                        answer = parsed
                except json.JSONDecodeError:
                    pass
            usage = result.get("usage") or {}

    if done.returncode and not answer:
        sys.exit(f"Antigravity failed: {(done.stderr or done.stdout)[-300:]}")
    if isinstance(usage, dict) and (
        usage.get("input_tokens") or usage.get("output_tokens")
    ):
        answer["_usage"] = {
            "input_tokens": int(usage.get("input_tokens") or 0),
            "output_tokens": int(usage.get("output_tokens") or 0),
        }
    print(json.dumps(answer))


if __name__ == "__main__":
    main()
