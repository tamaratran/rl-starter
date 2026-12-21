"""Answer one benchmark request with Claude Code, signed in to a Claude subscription.

Use it as a `command:` model, which sends the request as JSON on standard input:

python -m worlds.bench.extra "command:python -m worlds.bench.claude_code claude-sonnet-5-5" --env cups

Claude Code runs with no tools, no connectors, no skills and a one-line system prompt, and must
reply in the request's schema. It refuses to answer if the session has an API key or any tool
besides the structured reply. It is still not the API harness: Claude Code picks the reply limit
and thinking settings itself, and the benchmark records no tokens or cost for it.

Set CLAUDE_CODE_LOG to a file to keep each call's usage and rate-limit events, one JSON line each.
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
                "media_type": "image/jpeg"
                if Path(path).suffix == ".jpg"
                else "image/png",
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
        "--strict-mcp-config",  # without it the account's connectors (Drive, Docs) are tools
        "--disable-slash-commands",
        "--setting-sources",
        "",
        "--no-session-persistence",
        "--no-chrome",
        "--system-prompt",
        "Answer by calling the StructuredOutput tool. It is the request's submit_plan.",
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
    log = os.environ.get("CLAUDE_CODE_LOG")
    for row in done.stdout.splitlines():
        try:
            event = json.loads(row)
        except json.JSONDecodeError:
            continue
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            if event.get("apiKeySource") != "none":
                sys.exit(f"Claude Code is using a key: {event.get('apiKeySource')}")
            if event.get("tools") != ["StructuredOutput"]:
                sys.exit(f"Claude Code has tools: {event.get('tools')}")
        if log and kind in ("rate_limit_event", "result"):
            keep = (
                "type",
                "rate_limit_info",
                "is_error",
                "result",
                "usage",
                "modelUsage",
            )
            with open(log, "a") as file:
                file.write(json.dumps({k: event[k] for k in keep if k in event}) + "\n")
        if kind == "result":
            if event.get("is_error"):
                sys.exit(f"Claude Code failed: {str(event.get('result'))[:300]}")
            answer = event.get("structured_output") or {}
    if done.returncode and not answer:
        sys.exit(f"Claude Code failed: {(done.stderr or done.stdout)[-300:]}")
    print(json.dumps(answer))


if __name__ == "__main__":
    main()
