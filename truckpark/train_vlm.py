"""Reward-train three pretrained SmolVLM output rows on the final parking decision."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import save_file

from worlds.headless import replay
from worlds.vlm_policy import MODEL, REVISION, ActionTokenPolicy

from .env import DockyardEnv

LETTERS = "ABC"
BRAKE = (0, 0, 2)
MOVES = ((BRAKE,), ((0, -1, 1), BRAKE), ((0, -1, 2), BRAKE))
PROMPT = (
    "You are backing a trailer into the bay at one metre per second. "
    "The camera shows the rear of the trailer and the dark green rear stop line. "
    "Park the rear edge on the line and hold still. Choose one drive command. "
    "A: brake and hold now. B: reverse one more second then brake and hold. "
    "C: reverse two more seconds then brake and hold. Answer A, B or C."
)


def approach(offset):
    # A common scripted approach puts the driver at one of three braking distances.
    # The seeded simulator varies the initial pose within each distance.
    return [(0, -2, 2)] * 4 + [(0, -2, 1.7 - 0.5 * offset), (0, -1, 1.15)]


def stage(seed, offset):
    env = DockyardEnv()
    env.reset(seed=seed, options={"case": "straight"})
    for control in approach(offset):
        frame, _, terminal, truncated, _ = env.step(control)
        if terminal or truncated:
            raise RuntimeError("Scripted approach ended before the model decision")
    return env, frame


def camera_view(frame):
    # Fixed rear-bay camera crop. The model has no access to pose, offset or seed.
    return Image.fromarray(frame).crop((860, 216, 1044, 400))


def fingerprint(view):
    return hashlib.sha256(view.tobytes()).hexdigest()


def finish(env, action):
    executed = []
    total = 0.0
    for control in MOVES[action]:
        _, reward, terminal, truncated, _ = env.step(control)
        total += reward
        executed.append(control)
        if terminal or truncated:
            break
    return executed, total


def practice(driver, seeds):
    features, returns, views = [], [], set()
    for seed in seeds:
        for offset in range(3):
            rewards = []
            for action in range(len(MOVES)):
                env, frame = stage(seed, offset)
                if action == 0:
                    image = camera_view(frame)
                    views.add(fingerprint(image))
                    features.append(driver.encode(image))
                _, reward = finish(env, action)
                rewards.append(reward)
                env.close()
            returns.append(rewards)
    return torch.stack(features), torch.tensor(returns), views


def fit(driver, features, returns):
    # The frozen layers make these exact cached activations valid throughout training.
    # Precondition gradient ascent using the practice features' regularized Gram matrix.
    # This resolves small visual differences despite the shared prompt.
    rows = driver.original.clone().requires_grad_()
    gram = features @ features.T
    regularized = gram + 0.02 * torch.eye(len(features))
    for _ in range(120):
        logits = features @ rows.T
        # Temperature two gives low-probability actions more weight during practice.
        probabilities = (logits / 2).softmax(dim=1)
        expected_reward = (probabilities * returns).sum(dim=1).mean()
        (slope,) = torch.autograd.grad(expected_reward, logits)
        with torch.no_grad():
            update = torch.linalg.solve(regularized, slope).T @ features
            rows.add_(update, alpha=len(features) * 4)
    return rows.detach()


def evaluate(driver, seeds, label):
    traces = []
    for seed in seeds:
        for offset in range(3):
            env, frame = stage(seed, offset)
            view = camera_view(frame)
            action = driver.act(driver.encode(view))
            executed, reward = finish(env, action)
            env.close()
            trace = {
                "environment": "dockyard",
                "options": {"case": "straight"},
                "seed": seed,
                "policy": label,
                "actions": approach(offset) + executed,
                "model_choice": LETTERS[action],
                "image_sha256": fingerprint(view),
                "scripted_prefix_length": len(approach(offset)),
            }
            trace["verdict"] = replay(trace)
            if trace["verdict"]["score"] != reward:
                raise AssertionError("Simulator reward and independent replay differ")
            traces.append(trace)
    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path", type=Path, help="Local copy of the pinned HF revision"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Evaluate saved output rows instead of training"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    driver = ActionTokenPolicy(args.model_path, LETTERS, PROMPT)
    practice_seeds, test_seeds = range(8), range(910000, 910012)
    before = evaluate(driver, test_seeds, "SmolVLM base")
    training = {}
    path = args.checkpoint
    if path is None:
        features, returns, views = practice(driver, practice_seeds)
        rows = fit(driver, features, returns)
        path = args.output / "action_rows.safetensors"
        save_file(
            {"action_rows": rows}, path, metadata={"model": MODEL, "revision": REVISION}
        )
        test_views = {t["image_sha256"] for t in before}
        training = {
            "practice_contexts": len(features),
            "simulator_practice_rollouts": returns.numel(),
            "distinct_practice_images": len(views),
            "distinct_test_images": len(test_views),
            "distinct_test_images_absent_from_practice": len(test_views - views),
            "test_decisions_on_images_absent_from_practice": sum(
                t["image_sha256"] not in views for t in before
            ),
        }
    driver.restore(path)
    after = evaluate(driver, test_seeds, "SmolVLM reward-trained")
    report = {
        "model": MODEL,
        "revision": REVISION,
        "trainable_parameters": driver.original.numel(),
        "weight_delta_l2": (driver.head[driver.ids] - driver.original).norm().item(),
        **training,
        "test_contexts": len(before),
        "before_wins": sum(t["verdict"]["score"] for t in before),
        "after_wins": sum(t["verdict"]["score"] for t in after),
        "before_choices": [t["model_choice"] for t in before],
        "after_choices": [t["model_choice"] for t in after],
    }
    (args.output / "traces.json").write_text(
        json.dumps(before + after, indent=2) + "\n"
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
