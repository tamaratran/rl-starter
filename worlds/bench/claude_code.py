"""Answer one benchmark request with Claude Code, signed in to a Claude subscription.

Use it as a `command:` model, which sends the request as JSON on standard input:

python -m worlds.bench.extra "command:python -m worlds.bench.claude_code claude-sonnet-5-5" --env cups

Claude Code runs with no tools and an empty system prompt, and must reply in the request's schema.
It is still not the API harness: Claude Code picks the reply limit and thinking settings itself,
and tokens are not reported, so cost is unknown.
"""

import base64
import json
import os
import subprocess
import sys
from pathlib import Path


def message(request):
    content = [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": base64.b64encode(Path(path).read_bytes()).decode(),
            },
        }
        for path in request["images"]
    ]
    content.append({"type": "text", "text": request["prompt"]})
    return {"type": "user", "message": {"role": "user", "content": content}}


def main():
    request = json.load(sys.stdin)
    line = [
        "claude",
        "--print",
        "--model",
        sys.argv[1],
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
        "--tools",
        "",
        "--system-prompt",
        "Call the structured output tool with your answer.",
        "--json-schema",
        json.dumps(request["schema"]),
    ]
    keys = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")  # the subscription, not a key
    quiet = {k: v for k, v in os.environ.items() if k not in keys}
    done = subprocess.run(
        line,
        input=json.dumps(message(request)) + "\n",
        capture_output=True,
        text=True,
        env=quiet,
        cwd=Path(request["images"][0]).parent if request["images"] else None,
        check=False,
    )
    answer = {}
    for row in done.stdout.splitlines():
        try:
            event = json.loads(row)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "result":
            if event.get("is_error"):
                sys.exit(f"Claude Code failed: {str(event.get('result'))[:300]}")
            answer = event.get("structured_output") or {}
    if done.returncode and not answer:
        sys.exit(f"Claude Code failed: {(done.stderr or done.stdout)[-300:]}")
    print(json.dumps(answer))


if __name__ == "__main__":
    main()
