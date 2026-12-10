"""Practice with feedback on one start, then evaluate transfer on a fresh start."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .claude_code import ClaudeCode


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case: str
    seed: int = Field(ge=0)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    world: Literal["dockyard", "grocery"]
    task: str
    practice_attempts: int = Field(gt=0)
    held_out: Start


def run_practice(plan_path, directory, agent):
    plan = Plan.model_validate_json(plan_path.read_bytes())
    if plan.world == "dockyard":
        from truckpark.grade import replay
        from truckpark.mcp_eval import Task

        module = "truckpark.mcp_eval"
    else:
        from .grocery_mcp import Task, replay

        module = "worlds.grocery_mcp"
    task = Task.load(plan_path.parent / plan.task).model_dump()
    budget = task.get("max_drives", 1)
    test_task = Task.model_validate({**task, **plan.held_out.model_dump()}).model_dump()
    practice_start, _ = replay({**task, "actions": []})
    test_start, _ = replay({**test_task, "actions": []})
    if np.array_equal(practice_start, test_start):
        raise ValueError("The held-out start must differ from the practice start")
    directory.mkdir(parents=True, exist_ok=False)
    notes, results = [], []

    def trial(name, settings, practice):
        folder = directory / name
        folder.mkdir()
        print(f"Starting {name}", flush=True)
        output = folder / "attempt.json"
        timeout_seconds = None
        with TemporaryDirectory(dir=folder) as staging:
            live = Path(staging) / "attempt.json"
            try:
                agent.run_episode(
                    settings,
                    live,
                    list(notes),
                    server_name=plan.world,
                    module=module,
                    action_limit=budget,
                )
            except subprocess.TimeoutExpired as exc:
                if not live.is_file():
                    raise
                timeout_seconds = exc.timeout
            finally:
                # Both MCP servers publish each action by replacing the live file.
                # Freeze its last published version, even if the server outlives Claude.
                if live.is_file():
                    live.replace(output)
        trace = json.loads(output.read_text())
        frame, verdict = replay(trace)
        if timeout_seconds is not None:
            verdict["agent_timeout_seconds"] = timeout_seconds
        image = folder / "final.png"
        Image.fromarray(frame).save(image)
        result = {
            "trial": name,
            "case": trace["case"],
            "seed": trace["seed"],
            "notes_received": list(notes),
            "verdict": verdict,
        }
        if practice:
            note = agent.reflect(
                task["prompt"], trace["actions"], verdict, image, list(notes)
            )
            notes.append(note)
            result["note"] = note
        (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        results.append(result)
        print(f"{name}: {verdict['reason']} ({verdict['score']}/1)", flush=True)
        return verdict["score"]

    for number in range(1, plan.practice_attempts + 1):
        if trial(f"practice-{number}", task, practice=True):
            break
    trial("held-out", test_task, practice=False)
    scores = [row["verdict"]["score"] for row in results]
    report = {
        "agent": agent.version,
        "model": agent.model,
        "world": plan.world,
        "practice_attempt_limit": plan.practice_attempts,
        "first_try_success": scores[0],
        "success_within_budget": max(scores[:-1]),
        "held_out_success": scores[-1],
        "trials": results,
    }
    (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run_practice(args.plan, args.output_dir, ClaudeCode(args.model))
