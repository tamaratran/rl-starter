"""Finite-horizon policy gradient over recorded worker replies and simulator test branches."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from worlds.vlm_policy import MODEL, REVISION, ActionTokenPolicy

from . import dockyard
from .practice import CASES, TRAIN_SEEDS
from .protocol import CALL_COST, TASK, TEST_COST, WORKERS, question


def training_tree(driver, records):
    lookup = {(r["case"], r["seed"], r["worker"]): r for r in records}
    expected = {(c, s, w) for c in CASES for s in TRAIN_SEEDS for w in WORKERS}
    if set(lookup) != expected or len(records) != len(expected):
        raise ValueError("Expected exactly the prescribed practice split")
    return encode_contexts(
        driver,
        (
            (dockyard, case, seed, {w: lookup[case, seed, w] for w in WORKERS})
            for case in CASES
            for seed in TRAIN_SEEDS
        ),
    )


def encode_contexts(driver, contexts):
    features, roots = [], []
    for task, case, seed, workers in contexts:
        image, _ = task.scene(case, seed)

        def node(instruction, image=image):
            features.append(driver.encode(image, instruction))
            return len(features) - 1

        root = node(question("spawn", task=task))
        branches = []
        for worker in WORKERS:
            record = workers[worker]
            initial = record["first"]
            trace, _ = task.execute(case, seed, initial["proposal"])
            grade = trace["verdict"]
            draft = node(question("draft", worker, initial, task=task))
            failed, revised = None, None
            if not grade["score"]:
                failed = node(
                    question("failed", worker, initial, grade["reason"], task=task)
                )
                revised = task.execute(case, seed, record["revision"]["proposal"])[0][
                    "verdict"
                ]["score"]
            branches.append((draft, grade["score"], failed, revised))
        roots.append((root, branches))
    return torch.stack(features), roots


def objective(prob_b, roots):
    values = []
    for spawn, branches in roots:
        choices = []
        for draft, score, failed, revised in branches:
            tested = score - TEST_COST
            if failed is not None:
                tested = tested + prob_b[failed] * (revised - CALL_COST - score)
            choices.append(score + prob_b[draft] * (tested - score))
        values.append(
            choices[0] + prob_b[spawn] * (choices[1] - choices[0]) - CALL_COST
        )
    return torch.stack(values).mean()


def fit(driver, features, roots, output):
    rows = driver.original.clone().requires_grad_()
    regularized = features @ features.T + 0.02 * torch.eye(len(features))
    curve = []
    for i in range(201):
        logits = features @ rows.T
        probabilities = (logits / 2).softmax(dim=1)[:, 1]
        reward = objective(probabilities, roots)
        if i % 50 == 0:
            curve.append(float(reward.detach()))
        if i < 200:
            (slope,) = torch.autograd.grad(reward, logits)
            with torch.no_grad():
                update = torch.linalg.solve(regularized, slope).T @ features
                rows.add_(update, alpha=len(roots) * 4)
    save_file(
        {"action_rows": rows.detach()},
        output,
        metadata={"model": MODEL, "revision": REVISION, "tokens": "AB"},
    )
    return {
        "practice_expected_utility_every_50_updates": curve,
        "parameters": rows.numel(),
        "delta_l2": float((driver.original - rows.detach()).norm()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    driver = ActionTokenPolicy(args.model_path, "AB", TASK)
    features, roots = training_tree(driver, json.loads(args.practice.read_text()))
    print(json.dumps(fit(driver, features, roots, args.output)))


if __name__ == "__main__":
    main()
