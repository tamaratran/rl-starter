"""Answer one benchmark request with Codex, signed in to a ChatGPT subscription.

Use it as a `command:` model, which sends the request as JSON on standard input:

python -m worlds.bench.extra "command:python -m worlds.bench.codex gpt-6.3-astra" --env rubik

Codex runs in an empty folder with its shell, apps, plugins and web search switched off and
must reply in the request's schema. Codex still offers the model some tools, so the request
ends with a line telling it to use none, and a reply that used one is refused. It is not the
API harness: Codex adds its own instructions and picks the reply limit and thinking settings,
and the benchmark records no tokens or cost for it.

Set CODEX_LOG to a file to keep each call's token usage, one JSON line each.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

RULE = "\nAnswer from the pictures alone. Do not call any tool or run any command."
OFF = ("shell_tool", "unified_exec", "apps", "plugins", "memories")


def strict(schema):
    """Codex wants every object closed and every field required."""
    if isinstance(schema, dict):
        schema = {k: strict(v) for k, v in schema.items()}
        if schema.get("type") == "object":
            schema["additionalProperties"] = False
            schema["required"] = list(schema.get("properties", {}))
    elif isinstance(schema, list):
        schema = [strict(v) for v in schema]
    return schema


def main():
    request = json.load(sys.stdin)
    auth = Path.home() / ".codex" / "auth.json"
    if not auth.exists() or json.loads(auth.read_text()).get("OPENAI_API_KEY"):
        sys.exit("Codex is not signed in to a ChatGPT plan alone")
    with tempfile.TemporaryDirectory() as folder:
        form = Path(folder) / "schema.json"
        form.write_text(json.dumps(strict(request["schema"])))
        line = ["codex", "exec", "--model", sys.argv[1], "--json", "--ephemeral"]
        line += ["--skip-git-repo-check", "--sandbox", "read-only"]
        line += ["--ignore-user-config", "--ignore-rules"]
        line += ["--config", 'web_search="disabled"']
        for feature in OFF:
            line += ["--config", f"features.{feature}=false"]
        for image in request["images"]:
            line += ["--image", image]
        line += ["--output-schema", str(form), "-"]
        keys = ("OPENAI_API_KEY", "CODEX_API_KEY")  # the subscription, not a key
        done = subprocess.run(
            line,
            input=request["prompt"] + RULE,
            capture_output=True,
            text=True,
            env={k: v for k, v in os.environ.items() if k not in keys},
            cwd=folder,
            check=False,
        )
    answer, log = None, os.environ.get("CODEX_LOG")
    for row in done.stdout.splitlines():
        try:
            event = json.loads(row)
        except json.JSONDecodeError:
            continue
        item = event.get("item", {})
        if item and item.get("type") not in ("agent_message", "reasoning"):
            sys.exit(f"Codex used a tool: {item.get('tool') or item.get('type')}")
        if item.get("type") == "agent_message":
            answer = item.get("text")
        if event.get("type") in ("error", "turn.failed"):
            sys.exit(f"Codex failed: {json.dumps(event)[:300]}")
        if log and event.get("type") == "turn.completed":
            with open(log, "a") as file:
                file.write(json.dumps(event) + "\n")
    if done.returncode or answer is None:
        sys.exit(f"Codex failed: {(done.stderr or done.stdout)[-300:]}")
    print(json.dumps(json.loads(answer)))


if __name__ == "__main__":
    main()
