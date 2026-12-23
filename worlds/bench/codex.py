"""Answer one benchmark request with Codex, signed in to a ChatGPT subscription.

Use it as a `command:` model, which sends the request as JSON on standard input:

python -m worlds.bench.extra "command:python -m worlds.bench.codex gpt-6.3-astra" --env cups

Codex is an agent: left alone it runs shell commands, so a model can measure the pictures with
its own code or read this repository. Here every tool is switched off, and the harness refuses to
answer unless Codex itself reports that it cannot run anything. It is still not the API harness:
Codex picks the reply limit and thinking settings itself, and the benchmark records no tokens or
cost for it. A model may still ask for a tool; the call fails closed and shows in the events as a
`tool_call` that returned nothing.

Needs Codex 0.179 or later. Set CODEX_LOG to a file to keep each call's token usage, one JSON line
each.
"""

import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

OFF = (
    "shell_tool",
    "unified_exec",
    "code_mode_host",
    "view_image",
    "apps",
    "plugins",
    "remote_plugin",
    "browser_use",
    "browser_use_external",
    "in_app_browser",
    "computer_use",
    "image_generation",
    "sleep_tool",
    "tool_suggest",
    "defer_goal_tools",
    "memories",
)
CLOSED = (
    "code-mode host is disabled"  # Codex says this when nothing it is given can run
)

NOTE = "Your final JSON answer is the request's submit_plan; no tool is needed."


def line(model, images, schema, out, binary="codex"):
    """The Codex command for one request, with every tool off."""
    words = [binary, "exec", "-m", model, "--skip-git-repo-check", "--json"]
    words += ["-s", "read-only", "--ephemeral", "--ignore-user-config"]
    words += ["--ignore-rules", "--no-subagents", "-c", 'web_search="disabled"']
    for feature in OFF:
        words += ["--disable", feature]
    for image in images:
        words += ["-i", str(image)]
    return [*words, "--output-schema", str(schema), "-o", str(out), "-"]


def strict(node):
    """The schema as Codex accepts it: every object closed and every field required."""
    if isinstance(node, dict):
        node.pop("uniqueItems", None)
        if node.get("type") == "object":
            node["additionalProperties"] = False
            node["required"] = list(node.get("properties", {}))
        for value in node.values():
            strict(value)
    elif isinstance(node, list):
        for value in node:
            strict(value)
    return node


def toolless(events):
    """Whether Codex reported, in this run, that it could not run anything."""
    return any(
        event.get("type") == "item.completed"
        and event["item"].get("type") == "error"
        and CLOSED in event["item"].get("message", "")
        for event in events
    )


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


def main():
    request = json.load(sys.stdin)
    auth = Path.home() / ".codex" / "auth.json"
    if not auth.exists() or json.loads(auth.read_text()).get("OPENAI_API_KEY"):
        sys.exit("Codex is not signed in to a ChatGPT plan alone")
    images = [Path(image).resolve() for image in request["images"]]
    keys = ("OPENAI_API_KEY", "CODEX_API_KEY")  # the subscription, not a key
    quiet = {k: v for k, v in os.environ.items() if k not in keys}
    with tempfile.TemporaryDirectory() as folder:  # empty, and this call's alone
        schema, out = Path(folder) / "schema.json", Path(folder) / "answer.json"
        schema.write_text(json.dumps(strict(copy.deepcopy(request["schema"]))))
        done = subprocess.run(
            line(sys.argv[1], images, schema, out),
            input=f"{request['prompt']}\n\n{NOTE}",  # too long for an argument
            capture_output=True,
            text=True,
            env=quiet,
            cwd=folder,
            check=False,
        )
        answer = out.read_text() if out.exists() else None
    seen = events(done.stdout)
    if not toolless(seen):
        sys.exit("Codex did not report its tools off")
    if os.environ.get("CODEX_LOG"):
        with open(os.environ["CODEX_LOG"], "a") as file:
            for event in seen:
                if event.get("type") == "turn.completed":
                    file.write(json.dumps(event) + "\n")
    if done.returncode or answer is None:
        sys.exit(f"Codex failed: {(done.stderr or done.stdout)[-300:]}")
    print(json.dumps(json.loads(answer)))


if __name__ == "__main__":
    main()
