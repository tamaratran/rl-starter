"""Run an actual vision model on image observations and save replayable calls."""

import argparse
import json
from pathlib import Path

from anthropic import Anthropic

from .env import DockyardEnv
from .physics import CASES
from .tool import DRIVE_TOOL, GOAL, drive, image_url


def run(model, case, seed, limit):
    client = Anthropic(timeout=90, max_retries=1)
    env = DockyardEnv()
    frame, info = env.reset(seed=seed, options={"case": case})

    def image_part(frame):
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": image_url(frame).split(",", 1)[1],
            },
        }

    messages = [
        {"role": "user", "content": [{"type": "text", "text": GOAL}, image_part(frame)]}
    ]
    tool = {
        "name": "drive",
        "description": DRIVE_TOOL["description"],
        "input_schema": DRIVE_TOOL["parameters"],
    }
    actions = []
    for _ in range(limit):
        response = client.messages.create(
            model=model,
            messages=messages,
            max_tokens=400,
            tools=[tool],
            tool_choice={
                "type": "tool",
                "name": "drive",
                "disable_parallel_tool_use": True,
            },
        )
        calls = [
            item
            for item in response.content
            if item.type == "tool_use" and item.name == "drive"
        ]
        if len(calls) != 1:
            raise RuntimeError("Model did not issue one drive call")
        call = calls[0]
        args = call.input
        messages.append({"role": "assistant", "content": response.content})
        try:
            frame, _, terminated, truncated, info = drive(env, **args)
        except (TypeError, ValueError):
            content = "Invalid arguments. Use the drive tool's documented ranges."
        else:
            actions.append(args)
            print(f"{len(actions):02} {args} -> {info['reason']}", flush=True)
            if terminated or truncated:
                break
            content = [image_part(frame)]
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": call.id, "content": content}
                ],
            }
        )
    return {
        "model": model,
        "case": case,
        "seed": seed,
        "actions": actions,
        "reason": info["reason"] if env.done else "call limit",
        "score": int(info["success"]),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-sonnet-4-6")
    ap.add_argument("--case", choices=CASES, default="straight")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--output", type=Path, required=True)
    opts = ap.parse_args()
    result = run(opts.model, opts.case, opts.seed, opts.limit)
    opts.output.write_text(json.dumps(result, indent=2) + "\n")
