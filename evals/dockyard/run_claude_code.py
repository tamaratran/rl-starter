"""Launch Claude Code with the tools and prompt from a Dockyard visual eval."""

import argparse
import json
from pathlib import Path

from truckpark.grade import grade
from truckpark.mcp_eval import Task
from worlds.claude_code import ClaudeCode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", type=Path, default=Path(__file__).with_name("visual.json")
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    task = Task.load(args.task)
    attempt = ClaudeCode(args.model).run_episode(
        task.model_dump(),
        args.output,
        [],
        server_name="dockyard",
        module="truckpark.mcp_eval",
        action_limit=task.max_drives,
    )
    print(json.dumps(grade(attempt), indent=2))


if __name__ == "__main__":
    main()
