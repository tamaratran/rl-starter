"""Run an environment as an agent task: Codex with a shell in a fresh VM and the world's tools.

    E2B_API_KEY=... python -m worlds.agent run worlds.cameraman.agent gpt-6.3-astra

Each attempt starts a fresh E2B VM (`template.py`) with no internet and uploads the task's files
to `/home/user`. Codex runs on this machine, signed in to a ChatGPT plan, with its own tools off.
It gets `shell(command)`, which runs in the VM and never here, `look(path)`, which shows a
picture file from the VM, and the tools the task adds. The world runs here, so its answers never
enter the VM. When Codex stops, the task's answer file is downloaded from the VM and graded here.

A task is a module with:

- `NAME`: the folder under `evals/` its attempts are saved in;
- `PROMPT`: everything the agent is told;
- `ANSWER`: the file in `/home/user` that is graded;
- `files()`: `{name: bytes}` to upload to `/home/user` before the agent starts;
- `tools(server, kit)`: add the world's MCP tools; see `Kit`;
- `grade(text)`: the answer file's text to `{"score": ..., "reason": ...}`.

A task with several rounds (seeds) plays one per attempt: `--round N` reaches the task's tools and
`grade` as the environment variable `AGENT_ROUND`, and never enters the VM.

`--agent claude` runs Claude Code, signed in to a Claude subscription, the same way: its own
tools off, only the VM's tools on. Its attempts are saved in `evals/<NAME>/claude/`.

`worlds/cameraman/agent.py` is the first one.
"""

import argparse
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Annotated

from pydantic import Field

from worlds import walkthrough

HOME = "/home/user"
TEMPLATE = "whimsical-bench-agent"
CALLS = 400  # tool calls per attempt
MINUTES = 50  # the VM is deleted after this long
# Codex's own tools, all off: its shell would run on this machine, next to the answers.
# `code_mode_host` stays on: Codex reaches MCP tools only through its `exec`, which runs the
# model's JavaScript in a V8 isolate with no files, network or processes, only these tools.
OFF = (
    "shell_tool unified_exec view_image apps plugins remote_plugin browser_use "
    "browser_use_external in_app_browser computer_use image_generation sleep_tool tool_suggest "
    "defer_goal_tools memories"
).split()
LIMITS = f"You have {CALLS} tool calls and {MINUTES} minutes."


class Kit:
    """What a task's tools use: the VM, the call counter and the saved log."""

    def __init__(self, vm, log):
        self.blind = os.environ.get("AGENT_BLIND") == "1"
        self.vm = vm
        self.log = Path(log)
        (self.log.parent / "pictures").mkdir(exist_ok=True)
        self.count = 0

    def spend(self):
        """Call first in every tool: refuses once the attempt's calls are used."""
        if self.count >= CALLS:
            raise ValueError(f"All {CALLS} tool calls are used")

    def note(self, tool, given, text, image=None):
        """Save one call, with the picture it returned."""
        self.count += 1
        row = {"call": self.count, "at": time.time(), "tool": tool, "given": given, "text": text}
        if image is not None and not self.blind:
            row["picture"] = f"pictures/{self.count:03d}.jpg"
            image.convert("RGB").save(self.log.parent / row["picture"], quality=85)
        with self.log.open("a") as file:
            file.write(json.dumps(row) + "\n")

    def shown(self, image):
        """A PIL picture as the content a tool returns."""
        import base64

        from mcp.types import ImageContent, TextContent

        if self.blind:
            return TextContent(type="text", text="[picture withheld]")

        data = io.BytesIO()
        image.convert("RGB").save(data, "PNG")
        return ImageContent(
            type="image", mimeType="image/png", data=base64.b64encode(data.getvalue()).decode()
        )

    def put(self, path, image):
        """Save a PIL picture in the VM so the agent's code can read it."""
        if self.blind:
            return
        data = io.BytesIO()
        image.save(data, "PNG")
        self.vm.files.write(path, data.getvalue())


def serve(task):
    """The MCP server Codex talks to. Reads its VM and log from the environment."""
    from e2b import Sandbox
    from mcp.server.fastmcp import FastMCP
    from PIL import Image

    kit = Kit(Sandbox.connect(os.environ["AGENT_VM"]), os.environ["AGENT_LOG"])
    server = FastMCP("vm")

    @server.tool(structured_output=False)
    def shell(command: str, timeout: Annotated[int, Field(ge=1, le=300)] = 120):
        """Run a bash command in the VM, in /home/user. Returns its output and exit code."""
        kit.spend()
        try:
            done = kit.vm.commands.run(command, cwd=HOME, timeout=timeout)
            code, out, err = done.exit_code, done.stdout, done.stderr
        except Exception as problem:  # a failed command raises with its output
            code = getattr(problem, "exit_code", "error")
            out = getattr(problem, "stdout", "")
            err = getattr(problem, "stderr", "") or str(problem)
        text = f"exit {code}\n{out[-6000:]}" + (f"\nstderr:\n{err[-3000:]}" if err else "")
        kit.note("shell", {"command": command}, text)
        return text

    @server.tool(structured_output=False)
    def look(path: str):
        """See a picture file from the VM (PNG or JPEG), shrunk to fit 1024 pixels."""
        kit.spend()
        image = Image.open(io.BytesIO(bytes(kit.vm.files.read(path, format="bytes"))))
        image.thumbnail((1024, 1024))
        kit.note("look", {"path": path}, "", image)
        return [kit.shown(image)]

    task.tools(server, kit)
    server.run()


def strays(text):
    """Tool calls in Codex's events that did not go to the VM's tools."""
    found = []
    for row in text.splitlines():
        try:
            item = json.loads(row).get("item") or {}
        except (json.JSONDecodeError, AttributeError):
            continue
        kind = item.get("type")
        if kind == "mcp_tool_call" and item.get("server") != "vm":
            found.append(item.get("tool"))
        elif kind == "tool_call" and item.get("tool") not in ("exec", "wait"):
            found.append(item.get("tool"))
        elif kind in ("command_execution", "file_change", "web_search"):
            found.append(kind)
    return sorted(set(found))


def slim(text):
    """Codex's events without the pictures, which `calls.jsonl` already saves."""

    def cut(value):
        if isinstance(value, dict):
            return {k: "(picture)" if k == "data" and isinstance(v, str) else cut(v) for k, v in value.items()}  # fmt: skip
        return [cut(v) for v in value] if isinstance(value, list) else value

    rows = []
    for row in text.splitlines():
        try:
            rows.append(json.dumps(cut(json.loads(row))))
        except json.JSONDecodeError:
            rows.append(row)
    return "\n".join(rows) + "\n"


def line(name, model, out):
    """The Codex command for one attempt: its own tools off, the VM's tools on."""
    words = ["codex", "exec", "-m", model, "--skip-git-repo-check", "--json"]
    words += ["-s", "read-only", "--ephemeral", "--ignore-user-config"]
    words += ["--ignore-rules", "--no-subagents", "-c", 'web_search="disabled"']
    words += ["-c", 'developer_instructions="This benchmark is unattended. Use only the VM tools. Do not ask for input or contact the user. If images are unavailable, make your best attempt with the information available."']
    for feature in OFF:
        words += ["--disable", feature]
    here = Path(__file__).resolve().parents[2]
    words += ["-c", f'mcp_servers.vm.command="{sys.executable}"']
    words += ["-c", f'mcp_servers.vm.args=["-m","worlds.agent","serve","{name}"]']
    words += ["-c", f'mcp_servers.vm.cwd="{here}"']
    words += ["-c", "mcp_servers.vm.startup_timeout_sec=120"]
    words += ["-c", "mcp_servers.vm.tool_timeout_sec=330"]
    words += ["-c", 'mcp_servers.vm.default_tools_approval_mode="approve"']
    names = ("PATH", "E2B_API_KEY", "AGENT_VM", "AGENT_LOG", "AGENT_ROUND", "AGENT_BLIND")
    words += ["-c", f"mcp_servers.vm.env_vars={json.dumps(list(names))}"]
    return [*words, "-o", str(out), "-"]


def claude_line(name, model):
    """The Claude Code command for one attempt: its own tools off, the VM's tools on."""
    here = Path(__file__).resolve().parents[2]
    vm = {
        "command": sys.executable,
        "args": ["-m", "worlds.agent", "serve", name],
        "cwd": str(here),
        # The stdio server inherits the run's environment. Keep keys out of argv.
        "env": {"PYTHONPATH": str(here)},
    }
    words = ["claude", "--print", "--model", model, "--output-format", "stream-json"]
    words += ["--verbose", "--tools", "", "--strict-mcp-config"]
    words += ["--mcp-config", json.dumps({"mcpServers": {"vm": vm}})]
    words += ["--allowedTools", "mcp__vm", "--disable-slash-commands"]
    return [*words, "--setting-sources", "", "--no-session-persistence", "--no-chrome"]


def claude_strays(text):
    """Tool calls in Claude Code's events that did not go to the VM's tools."""
    found = set()
    for row in text.splitlines():
        try:
            content = json.loads(row)["message"]["content"]
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type", "").endswith("tool_use"):
                name = part.get("name") or "unknown"
                if not name.startswith("mcp__vm__"):
                    found.add(name)
    return sorted(found)


def claude_reply(text):
    """The last thing Claude Code said."""
    for row in reversed(text.splitlines()):
        try:
            event = json.loads(row)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            return str(event.get("result", ""))
    return ""


UNATTENDED = (
    "This benchmark is unattended. Use only the tools of the `vm` MCP server. Do not ask for "
    "input or contact the user. If images are unavailable, make your best attempt with the "
    "information available.\n\n"
)
ANTIGRAVITY_OFF = {
    "permissions": {
        "allow": ["mcp(*)"],
        "deny": [
            "command(*)",
            "unsandboxed(*)",
            "write_file(*)",
            "edit_file(*)",
            "web_fetch(*)",
            "web_search(*)",
        ],
    }
}


def antigravity_line(model):
    """The Antigravity command for one attempt: its own tools denied, the VM's tools on.

    Antigravity takes MCP servers only from its saved configuration, so this saves one server,
    `vm`, that serves whichever task `AGENT_TASK` names. The server inherits the run's
    environment, so attempts can run side by side.
    """
    from worlds.bench.antigravity_strict import listed

    here = Path(__file__).resolve().parents[2]
    words = ["agy", "mcp", "add", "--env", f"PYTHONPATH={here}", "vm", sys.executable]
    subprocess.run([*words, "--", "-m", "worlds.agent", "serve", "-"], check=True, capture_output=True)  # fmt: skip
    words = ["agy", "--model", listed(model), "--input-format", "stream-json"]
    words += ["--output-format", "stream-json", "--disable-slash-commands", "--no-server"]
    return [*words, "--settings", json.dumps(ANTIGRAVITY_OFF), "-p="]


def antigravity_strays(text):
    """Tool calls in Antigravity's events that did not go to the VM's tools."""
    found = set()
    for row in text.splitlines():
        try:
            step = json.loads(row).get("step_update") or {}
        except (json.JSONDecodeError, AttributeError):
            continue
        if step.get("step_type") != "tool" or step.get("state") != "DONE":
            continue
        given = (step.get("tool_info") or {}).get("parameters") or {}
        tool = step.get("tool_name") or "unknown"
        # Antigravity keeps each MCP tool's description in a file the model reads first, and
        # saves the pictures the VM's tools return where the model can open them again.
        kept = Path.home() / ".gemini" / "antigravity-cli"
        path = str(given.get("Path", ""))
        schema = tool == "read_file" and (
            path.startswith(f"{kept / 'mcp' / 'vm'}/")
            or (path.startswith(f"{kept / 'brain'}/") and "/.system_generated/steps/" in path)
        )
        if not schema and not (tool == "call_mcp_tool" and given.get("ServerName") == "vm"):
            found.add(tool)
    return sorted(found)


def antigravity_reply(text):
    """The last thing Antigravity said."""
    for row in reversed(text.splitlines()):
        try:
            event = json.loads(row)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("event") == "result":
            return str(event["result"].get("response", ""))
    return ""


def run(name, model, folder=None, number=0, agent="codex", blind=False):
    from e2b import Sandbox

    os.environ["AGENT_ROUND"] = str(number)

    task = importlib.import_module(name)
    auth = Path.home() / ".codex" / "auth.json"
    if agent == "codex" and (
        not auth.exists() or json.loads(auth.read_text()).get("OPENAI_API_KEY")
    ):
        sys.exit("Codex is not signed in to a ChatGPT plan alone")
    folder = Path(folder or f"evals/{task.NAME}/{agent}").resolve()
    folder = folder / f"{model}-{time.strftime('%Y%m%d-%H%M%S')}"
    folder.mkdir(parents=True)
    # No internet: this repository is public, and it holds the answers.
    vm = Sandbox.create(TEMPLATE, timeout=MINUTES * 60, allow_internet_access=False)
    started = time.time()
    previous = walkthrough.enabled
    try:
        walkthrough.enabled = not blind
        for file, data in task.files().items():
            if blind and file.lower().endswith((".png", ".jpg", ".jpeg", ".mp4", ".webp")):
                continue
            vm.files.write(f"{HOME}/{file}", data)
        # the subscription, not a key
        keys = (
            "OPENAI_API_KEY",
            "CODEX_API_KEY",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
        )
        env = {k: v for k, v in os.environ.items() if k not in keys}
        env["AGENT_BLIND"] = str(int(blind))
        env |= {"AGENT_VM": vm.sandbox_id, "AGENT_LOG": str(folder / "calls.jsonl")}
        prompt = task.PROMPT
        if agent == "claude":
            words = claude_line(name, model)
        elif agent == "antigravity":
            env = {k: v for k, v in env.items() if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
            env["AGENT_TASK"] = name
            words = antigravity_line(model)
            prompt = json.dumps({"event": "user", "message": {"role": "user", "content": [{"type": "text", "text": UNATTENDED + task.PROMPT}]}}) + "\n"  # fmt: skip
        else:
            words = line(name, model, folder / "reply.txt")
        with tempfile.TemporaryDirectory() as empty:
            done = subprocess.run(
                words,
                input=prompt,
                capture_output=True,
                text=True,
                env=env,
                cwd=empty,
                timeout=MINUTES * 60 - 60,
                check=False,
            )
        (folder / "events.jsonl").write_text(slim(done.stdout))
        if agent == "claude":
            (folder / "reply.txt").write_text(claude_reply(done.stdout))
        if agent == "antigravity":
            (folder / "reply.txt").write_text(antigravity_reply(done.stdout))
        try:
            answer = vm.files.read(f"{HOME}/{task.ANSWER}")
        except Exception:
            answer = None
    finally:
        walkthrough.enabled = previous
        vm.kill()
    if answer:
        (folder / task.ANSWER).write_text(answer)
        verdict = task.grade(answer)
    else:
        verdict = {"score": 0.0, "reason": f"no {task.ANSWER} in the VM"}
    log = folder / "calls.jsonl"
    row = {
        "environment": task.NAME,
        "blind": blind,
        "agent": agent,
        "model": model,
        "round": number,
        "prompt": task.PROMPT,
        "calls": len(log.read_text().splitlines()) if log.exists() else 0,
        "seconds": round(time.time() - started),
        f"{agent}_exit": done.returncode,
        # anything here voids the attempt
        "other_tools": {"claude": claude_strays, "antigravity": antigravity_strays}.get(agent, strays)(done.stdout),  # fmt: skip
    } | verdict
    if not blind and name.removeprefix("worlds.").removesuffix(".agent") in {
        "cameraman", "concert3d", "cottagebowl3d", "dockyard3d", "earthquake",
        "hotelroom", "labyrinth", "mirror", "spacewalk3d",
    }:
        row["renderer"] = "walkthrough"
    (folder / "result.json").write_text(json.dumps(row, indent=1))
    print(json.dumps({k: v for k, v in row.items() if k != "prompt"}))
    if done.returncode:
        print(done.stderr[-600:], file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=["run", "serve", "grade"])
    parser.add_argument("task", help="the task's module, such as worlds.cameraman.agent")
    parser.add_argument("model", nargs="?", help="the model to run, or the file to grade")
    parser.add_argument("--out")
    parser.add_argument("--round", type=int, default=0, help="which round of the task to play")
    parser.add_argument("--agent", choices=["codex", "claude", "antigravity"], default="codex")
    parser.add_argument("--blind", action="store_true", help="withhold all supplied pictures and videos")
    args = parser.parse_args()
    if args.what == "serve":
        task = importlib.import_module(os.environ["AGENT_TASK"] if args.task == "-" else args.task)
        walkthrough.enabled = os.environ.get("AGENT_BLIND") != "1"
        serve(task)
    elif args.what == "grade":
        os.environ["AGENT_ROUND"] = str(args.round)
        print(json.dumps(importlib.import_module(args.task).grade(Path(args.model).read_text())))
    else:
        run(args.task, args.model, args.out, args.round, args.agent, args.blind)
