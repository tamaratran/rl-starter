"""Dispatch worker calls and sandbox tests; route decisions are supplied by a policy callable."""

import json

from . import dockyard

WORKERS = ("astra", "fable")
CALL_COST, TEST_COST = 0.04, 0.01
BUDGET = (
    f"each worker call costs {CALL_COST} and a sandbox test costs {TEST_COST}. "
    "You may ask for one revision after a failed test. Choose A or B. "
)


TASK = dockyard.ROUTER_GOAL + BUDGET


def question(stage, worker=None, reply=None, failure=None, *, task=dockyard):
    instruction = task.ROUTER_GOAL + BUDGET
    if stage == "spawn":
        return instruction + "Select the worker. A: Astra. B: Fable."
    draft = json.dumps(reply["proposal"], separators=(",", ":"))
    context = f"{worker} proposed {draft}. "
    if stage == "draft":
        return (
            instruction + context + "A: submit. B: test the plan in a simulator copy."
        )
    if stage == "failed":
        return (
            instruction
            + context
            + f"Test result: {failure}. A: submit as is. B: ask the worker to reason again and revise."
        )
    raise ValueError(stage)


def episode(case, seed, strategy, choose, worker_call, *, task=dockyard):
    image, prompt = task.scene(case, seed)
    events = []
    controlled = strategy in ("untrained", "trained")
    if controlled:
        worker = WORKERS[choose(image, question("spawn", task=task))]
    else:
        worker = strategy.split("-")[0]
    reply = worker_call(worker, prompt, image, task.SCHEMA)
    events.append({"action": "spawn", "worker": worker, "reply": reply})
    test = (
        choose(image, question("draft", worker, reply, task=task))
        if controlled
        else strategy.endswith("-test")
    )
    if test:
        trial, history = task.execute(case, seed, reply["proposal"])
        grade = trial["verdict"]
        events.append({"action": "test", "verdict": grade})
        if not grade["score"]:
            rethink = (
                choose(
                    image, question("failed", worker, reply, grade["reason"], task=task)
                )
                if controlled
                else True
            )
            if rethink:
                request = task.revision(prompt, reply["proposal"], trial, history)
                reply = worker_call(worker, request, image, task.SCHEMA)
                events.append({"action": "revise", "worker": worker, "reply": reply})
    # Only the submitted plan drives the graded simulator; the sandbox can't move it.
    trace, _ = task.execute(case, seed, reply["proposal"])
    events.append({"action": "submit"})
    calls = sum(e["action"] in ("spawn", "revise") for e in events)
    score = trace["verdict"]["score"]
    return {
        "strategy": strategy,
        "case": case,
        "seed": seed,
        "events": events,
        "worker_calls": calls,
        "tests": int(bool(test)),
        "utility": score - CALL_COST * calls - TEST_COST * bool(test),
        "trace": trace,
    }
