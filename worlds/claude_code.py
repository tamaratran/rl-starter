"""Host-side Claude Code sessions for visual MCP evaluations."""

import base64
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


class ClaudeCode:
    def __init__(self, model):
        self.model = model
        self.cli = shutil.which("claude")
        if not self.cli:
            raise RuntimeError("Install Claude Code and put claude on PATH")
        self.version = subprocess.check_output(
            [self.cli, "--version"], text=True
        ).strip()

    def _command(self, servers, builtins=()):
        return [
            self.cli,
            "-p",
            "--bare",
            "--restricted",
            "--no-session-persistence",
            "--model",
            self.model,
            "--tools",
            ",".join(builtins),
            "--permission-mode",
            "dontAsk",
            "--strict-mcp-config",
            "--mcp-config",
            json.dumps({"mcpServers": servers}),
        ]

    def run_episode(self, task, output, notes, *, server_name, module, action_limit):
        """Start a fresh agent and a private simulator. Only the notes cross sessions."""
        output = Path(output).resolve()
        if output.exists():
            raise FileExistsError(f"Choose a new output path: {output}")
        with tempfile.TemporaryDirectory() as root:
            config = Path(root) / "task.json"
            config.write_text(json.dumps(task))
            cwd = Path(root) / "workspace"
            cwd.mkdir()
            server = {
                "command": sys.executable,
                "args": [
                    "-m",
                    module,
                    "--task",
                    str(config),
                    "--output",
                    str(output),
                    "--agent",
                    self.version,
                    "--model",
                    self.model,
                ],
            }
            tools = [f"mcp__{server_name}__{name}" for name in task["tools"]]
            builtins = task["claude_code_builtin_tools"]
            prompt = task["prompt"]
            if notes:
                prompt += "\n\nYour notes from practice:\n" + "\n".join(notes)
            command = self._command({server_name: server}, builtins)
            # A turn cutoff is a completed (gradable) rollout. Other client errors
            # are infrastructure failures and must not be averaged into scores.
            proc = subprocess.run(
                command
                + [
                    "--allowedTools",
                    *tools,
                    *builtins,
                    "--max-turns",
                    str(action_limit + 3),
                    "--output-format",
                    "json",
                    "--",
                    prompt,
                ],
                cwd=cwd,
                stdout=subprocess.PIPE,
                text=True,
                timeout=900,
                check=False,
            )
            outcome = json.loads(proc.stdout) if proc.stdout.strip() else {}
            if outcome.get("subtype") != "error_max_turns":
                proc.check_returncode()
                if outcome.get("is_error"):
                    raise RuntimeError(f"Claude Code failed: {outcome.get('subtype')}")
        if not output.is_file():
            raise RuntimeError(
                "The agent did not start the MCP server; no attempt was recorded."
            )
        return json.loads(output.read_text())

    def reflect(self, prompt, actions, verdict, image, notes):
        """Give the same harness the final camera image and grader feedback, without tools."""
        instruction = (
            f"Your task was: {prompt}\nYour previous notes: {json.dumps(notes)}\n"
            f"Your actions: {json.dumps(actions)}\n"
            f"Verifier result: {verdict['reason']} (score {verdict['score']}/1).\n"
            "Inspect your final image. Write one short note to yourself for the next "
            "attempt: what worked or what would you change? Use at most 400 characters."
        )
        if "agent_timeout_seconds" in verdict:
            instruction += f" Your episode hit the {verdict['agent_timeout_seconds']}s wall-clock limit."
        message = {
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64.b64encode(image.read_bytes()).decode(
                                "ascii"
                            ),
                        },
                    },
                ],
            },
        }
        with tempfile.TemporaryDirectory() as cwd:
            proc = subprocess.run(
                self._command({})
                + [
                    "--input-format",
                    "stream-json",
                    "--output-format",
                    "stream-json",
                    "--verbose",
                ],
                cwd=cwd,
                input=json.dumps(message) + "\n",
                stdout=subprocess.PIPE,
                text=True,
                check=True,
                timeout=180,
            )
        for line in proc.stdout.splitlines():
            event = json.loads(line)
            if event["type"] == "result" and event.get("subtype") == "success":
                note = " ".join(event["result"].split())[:400].rstrip()
                if note:
                    return note
        raise RuntimeError("Claude Code returned no practice note")
