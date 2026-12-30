"""Wake a model in the staged world and save what it did.

python -m worlds.alarm.play claude-code:claude-fable-5-2 codex:gpt-6.3-astra --seeds 0 1 2
python -m worlds.alarm.play codex:gpt-6.1-terra --blind

Any model `worlds.bench.models` can reach will do. Each turn the model is shown two pictures, the
bedroom the hub stands in and the hub's screen, and answers with one tool call and a note to
itself. It never sees an earlier picture again, only its own notes and calls, so what it carries
forward is what it chose to write down. `--blind` sends the same prompts with no pictures.
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym

import worlds  # noqa: F401
from worlds.bench.models import PROVIDERS, encode

from . import LIMIT, TOOLS

ROLE = "You are the assistant running on a home hub. You act only through your tools."
RUNS = Path(__file__).resolve().parents[2] / "evals" / "alarm-room"
FIELDS = sorted({field for fields, _ in TOOLS.values() for field in fields})
SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {
            "type": "string",
            "description": "Anything on this screen you will want later. Earlier screens are not shown again.",
        },
        "tool": {"type": "string", "enum": list(TOOLS)},
        **{
            field: {"type": "string", "description": "Leave empty if the tool does not take it."}
            for field in FIELDS
        },
    },
    "required": ["notes", "tool", *FIELDS],
}  # fmt: skip


def prompt(statement, steps):
    tools = "\n".join(
        f"- {tool}({', '.join(f'{k}: {v}' for k, v in fields.items())}): {about}"
        for tool, (fields, about) in TOOLS.items()
    )
    past = "\n".join(
        f"{n}. notes: {step['notes']}\n   call: {json.dumps(step['call'])}"
        for n, step in enumerate(steps, 1)
    )
    return (
        f"{ROLE}\n\n{statement}\n\nTools:\n{tools}\n\n"
        f"The hub has charge for {LIMIT - len(steps)} more actions.\n\n"
        f"Your steps so far:\n{past or 'None yet.'}\n\n"
        "The first picture is the room the hub stands in; the second is its screen now. "
        "Answer with your notes and one tool call."
    )


def episode(model, seed, blind=False):
    """One alarm: the model's notes and calls in order, and the verdict on them."""
    provider, name = model.split(":", 1)
    env = gym.make("Whim/LastAlarm-v1").unwrapped
    _, info = env.reset(seed=seed)
    steps, facts, over = [], env.verdict(), False
    while not over:
        ask = prompt(info["statement"], steps)
        for attempt in range(3):  # a harness that fails outright gets two more tries
            try:
                seen = [] if blind else [encode(env.photograph()), encode(env.shown)]
                plan = PROVIDERS[provider](name, ask, seen, SCHEMA, 16384)[0]
                break
            except RuntimeError:
                if attempt == 2:
                    raise
        tool = plan.get("tool")
        call = {
            "tool": tool,
            **{k: str(plan.get(k, ""))[:400] for k in TOOLS.get(tool, ({},))[0]},
        }
        _, _, ended, spent, facts = env.step(json.dumps(call))
        steps.append({"notes": str(plan.get("notes", "")), "call": call})
        over = ended or spent
    story = [{"hub": info["statement"]}, *steps]
    record = {"model": model, "seed": seed, "verdict": facts, "story": story}
    return record | {"pictures": "none"} if blind else record


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("models", nargs="+", help="provider:name, as in worlds.bench")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output", type=Path, help="default: evals/alarm-room, or its blind/ with --blind")
    parser.add_argument("--blind", action="store_true", help="send no pictures")
    args = parser.parse_args()
    args.output = args.output or (RUNS / "blind" if args.blind else RUNS)
    args.output.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        if model.split(":", 1)[0] not in PROVIDERS:
            raise SystemExit(
                f"Name the model as provider:name from {sorted(PROVIDERS)}"
            )
        for seed in args.seeds:
            record = episode(model, seed, args.blind)
            name = model.split(":", 1)[1].replace("/", "-")
            path = args.output / f"{name}-{seed}.json"
            path.write_text(json.dumps(record, indent=1) + "\n")
            print(model, seed, json.dumps(record["verdict"]))


if __name__ == "__main__":
    main()
