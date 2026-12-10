"""Launch Claude Code with the tools and prompt from a Dockyard visual eval."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from truckpark.grade import grade
from truckpark.mcp_eval import Task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", type=Path, default=Path(__file__).with_name("visual.json")
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    task = Task.load(args.task)
    output = args.output.resolve()
    if output.exists():
        parser.error("Choose a new output path for each run")
    claude = shutil.which("claude")
    if not claude:
        parser.error("Install the Claude Code CLI and put claude on PATH")
    version = subprocess.check_output([claude, "--version"], text=True).strip()
    with tempfile.TemporaryDirectory() as work:
        server = {
            "command": sys.executable,
            "args": [
                "-m",
                "truckpark.mcp_eval",
                "--task",
                str(args.task.resolve()),
                "--output",
                str(output),
                "--agent",
                version,
                "--model",
                args.model,
            ],
        }
        tools = ["mcp__dockyard__" + name for name in task.tools]
        subprocess.run(
            [
                claude,
                "-p",
                "--bare",
                "--restricted",
                "--no-session-persistence",
                "--model",
                args.model,
                "--tools",
                ",".join(task.claude_code_builtin_tools),
                "--permission-mode",
                "dontAsk",
                "--strict-mcp-config",
                "--mcp-config",
                json.dumps({"mcpServers": {"dockyard": server}}),
                "--allowedTools",
                *tools,
                *task.claude_code_builtin_tools,
                "--max-turns",
                str(task.max_drives + 3),
                "--",
                task.prompt,
            ],
            cwd=work,
            check=True,
            timeout=900,
        )
    if not output.exists():
        parser.exit(
            1,
            "Claude Code did not start the Dockyard MCP server. No attempt recorded.\n",
        )
    print(json.dumps(grade(json.loads(output.read_text())), indent=2))


if __name__ == "__main__":
    main()
