"""Fit a visual flight policy using simulator returns and Claude-proposed revisions."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from worlds.headless import replay
from worlds.spacewalk import ACTIONS, GOAL, MAX_SPEED, Spacewalk
from worlds.spacewalk.train import state

SIGNS = ("-", "0", "+")
TEST_START = 770001
MODEL = "claude-sonnet-4-6"
FEATURES = (
    "The four characters of a pattern are, in order, the sign of horizontal target offset "
    "(right is +), vertical target offset (down is +), horizontal drift, vertical drift. "
    "Use -, 0, + or wildcard *. The first matching rule selects one control for one tick. "
    "The amber target switches to the airlock after repair. The interpreter reads only RGB."
)


def key(frame):
    dx, dy, vx, vy, _ = state(frame)
    return "".join(
        SIGNS[int(np.sign(v)) + 1]
        for v in (dx - 2, dy - 2, vx - MAX_SPEED, vy - MAX_SPEED)
    )


def control(rules, signals):
    for rule in rules:
        if all(want in ("*", actual) for want, actual in zip(rule["when"], signals)):
            return rule["control"]
    raise ValueError("Policy needs a final wildcard rule")


def check(rules):
    if not isinstance(rules, list) or not rules:
        raise ValueError("Submit a nonempty list of rules")
    for rule in rules:
        pattern = rule.get("when") if isinstance(rule, dict) else None
        if (
            not isinstance(pattern, str)
            or len(pattern) != 4
            or set(pattern) - set("-0+*")
            or rule.get("control") not in ACTIONS
        ):
            raise ValueError(
                f"Invalid rule {rule!r}. Use four characters from -0+* and one named control."
            )
    if rules[-1]["when"] != "****":
        raise ValueError("End with ****")
    return rules


def from_attempt(trace):
    """Initialize the student from the model's most frequent action in each observed state."""
    if trace["environment"] != "spacewalk" or not trace["actions"]:
        raise ValueError("Supply a nonempty Spacewalk model attempt")
    actions = defaultdict(Counter)
    with Spacewalk() as env:
        obs, _ = env.reset(seed=trace["seed"])
        for action in trace["actions"]:
            actions[key(obs)][ACTIONS[action]] += 1
            obs, _, _, _, _ = env.step(action)
    return [
        {"when": k, "control": counts.most_common(1)[0][0]}
        for k, counts in actions.items()
    ] + [{"when": "****", "control": "coast"}]


def flight(rules, seed):
    actions = []
    experience = []
    with Spacewalk() as env:
        frame, _ = env.reset(seed=seed)
        while True:
            signals = key(frame)
            choice = control(rules, signals)
            action = ACTIONS.index(choice)
            actions.append(action)
            frame, reward, done, _, info = env.step(action)
            experience.append([signals, choice, round(reward, 2)])
            if done:
                break
    trace = {
        "environment": "spacewalk",
        "policy": "Claude · learned flight rules",
        "seed": seed,
        "options": {},
        "actions": actions,
    }
    trace["verdict"] = replay(trace)
    assert trace["verdict"]["score"] == info["score"]
    return trace, experience


def layouts(source_seed):
    """Reserve unique airlock/panel pairs; seed uniqueness alone is insufficient."""
    with Spacewalk() as env:

        def layout(seed):
            env.reset(seed=seed)
            return env.airlock, env.panel

        seen = {layout(source_seed)}

        def take(start, n):
            seeds = []
            seed = start
            while len(seeds) < n:
                pair = layout(seed)
                if pair not in seen:
                    seen.add(pair)
                    seeds.append(seed)
                seed += 1
            return seeds

        held = take(TEST_START, 100)
        practice = [source_seed, *take(9000, 11)]
        final = take(880000, 100)
    return practice, held, final


def evaluate(rules, seeds):
    grades = []
    example = None
    for seed in seeds:
        trace, steps = flight(rules, seed)
        grade = trace["verdict"]
        grades.append(grade)
        if not grade["score"] and example is None:
            example = {"steps": steps, "outcome": grade["reason"]}
    return {
        "wins": sum(g["score"] for g in grades),
        "mean_return": round(sum(g["total_reward"] for g in grades) / len(seeds), 4),
        "failure_example": example,
    }


def rank(result):
    return result["wins"], result["mean_return"]


def refine(rules, seeds):
    """Try single-state replacements on failed practice flights, keeping reward improvements."""
    progress = [evaluate(rules, seeds)]
    for _ in range(12):
        failure = progress[-1]["failure_example"]
        if failure is None:
            break
        best = progress[-1]
        selected = None
        for signals in sorted({step[0] for step in failure["steps"]}):
            current = control(rules, signals)
            for action in ACTIONS:
                if action == current:
                    continue
                change = {"when": signals, "control": action}
                grade = evaluate([change, *rules], seeds)
                if rank(grade) > rank(best):
                    best, selected = grade, change
        if selected is None:
            break
        rules = [selected, *[r for r in rules if r["when"] != selected["when"]]]
        progress.append({"change": selected, **best})
    return rules, progress


def propose(client, model, history):
    rule = {
        "type": "object",
        "properties": {
            "when": {"type": "string", "pattern": "^[-0+*]{4}$"},
            "control": {"type": "string", "enum": list(ACTIONS)},
        },
        "required": ["when", "control"],
    }
    spec = {
        "name": "submit_policy",
        "description": "Submit an ordered flight policy and a short note for a pilot reading the suit display.",
        "input_schema": {
            "type": "object",
            "properties": {
                "rules": {"type": "array", "items": rule},
                "pilot_note": {"type": "string"},
            },
            "required": ["rules", "pilot_note"],
        },
    }
    prompt = (
        f"{GOAL} A brake sets both drift components to zero before moving. "
        "Velocity then moves the suit one tick, including on a latch. "
        f"{FEATURES} End with ****. Optimize completed returns, then the simulator reward. "
        "Use trial feedback to revise the policy. Include a reusable visual piloting note. "
        f"Prior candidates and training feedback: {json.dumps(history)}"
    )
    response = client.messages.create(
        model=model,
        max_tokens=3000,
        messages=[{"role": "user", "content": prompt}],
        tools=[spec],
        tool_choice={
            "type": "tool",
            "name": "submit_policy",
            "disable_parallel_tool_use": True,
        },
    )
    calls = [
        b
        for b in response.content
        if b.type == "tool_use" and b.name == "submit_policy"
    ]
    if len(calls) != 1 or response.stop_reason == "max_tokens":
        return {
            "error": "Submit one complete, compact policy.",
            "response_id": response.id,
        }
    return {
        "rules": calls[0].input.get("rules"),
        "pilot_note": calls[0].input.get("pilot_note"),
        "response_id": response.id,
    }


def fit(source, output, model=MODEL, rounds=6, proposals=None):
    from anthropic import Anthropic

    from worlds.vision_eval import save

    if rounds < 1:
        raise ValueError("Use at least one proposal")
    output.mkdir(parents=True, exist_ok=False)
    initial = json.loads(source.read_text())
    practice, held, final = layouts(initial["seed"])
    rules = from_attempt(initial)
    history = [{"rules": rules, **evaluate(rules, practice)}]
    best = 0
    if proposals is None:
        client = Anthropic(timeout=90)
        candidates = (propose(client, model, history) for _ in range(rounds))
    else:
        # Re-evaluate the submissions. Stored performance fields never enter selection.
        candidates = (
            {
                k: v
                for k, v in row.items()
                if k in {"rules", "pilot_note", "response_id", "error"}
            }
            for row in json.loads(proposals.read_text())[1:]
        )
    for candidate in candidates:
        history.append(candidate)
        try:
            check(candidate["rules"])
            if not isinstance(candidate.get("pilot_note"), str):
                raise TypeError("Supply a pilot note")
        except (KeyError, TypeError, ValueError) as exc:
            candidate.setdefault("error", str(exc))
        else:
            candidate.update(evaluate(candidate["rules"], practice))
            if rank(candidate) > rank(history[best]):
                best = len(history) - 1
        save(output / "practice.json", history)
        if history[best]["wins"] == len(practice):
            break
    # Freeze the selected program before running either held-out evaluation.
    winner = history[best]
    policy = {
        "model": model,
        "rules": winner["rules"],
        "pilot_note": winner.get("pilot_note", ""),
    }
    save(output / "policy.json", policy)
    report = {
        "practice_seeds": practice,
        "test_seeds": held,
        "selected": best,
        "before": evaluate(rules, held),
        "after": evaluate(policy["rules"], held),
    }
    save(output / "report.json", report)
    refined, progress = refine(policy["rules"], practice)
    save(
        output / "refined.json",
        {
            "model": model,
            "rules": refined,
            "pilot_note": "Read the four signs in order. Execute the control of the FIRST matching rule. * matches any sign. Earlier rules override later rules.",
        },
    )
    final_report = {
        "practice": progress,
        "test_seeds": final,
        "initial": evaluate(rules, final),
        "proposal": evaluate(policy["rules"], final),
        "refined": evaluate(refined, final),
    }
    save(output / "refinement.json", final_report)
    print(
        final_report["initial"]["wins"],
        "->",
        final_report["refined"]["wins"],
        "of",
        len(final),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument(
        "--proposals",
        type=Path,
        help="Re-run recorded proposals and reward search offline",
    )
    args = parser.parse_args()
    fit(args.source, args.output, args.model, args.rounds, args.proposals)
