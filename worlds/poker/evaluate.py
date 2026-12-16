"""Evaluate a baseline policy or vision model on masked poker showdown hands."""

import argparse
import base64
import io
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image

import worlds  # noqa: F401


def _encode_png(frame: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


def predict_anthropic(model: str, frame: np.ndarray, prompt: str) -> tuple[int, str]:
    """Ask an Anthropic vision model to predict the showdown winner from a masked frame."""
    import anthropic

    client = anthropic.Anthropic()
    tool = {
        "name": "predict_winner",
        "description": "Predict which player wins the poker showdown before cards are revealed.",
        "input_schema": {
            "type": "object",
            "properties": {
                "winner": {
                    "type": "integer",
                    "enum": [0, 1],
                    "description": "0 for Player 0 (left HUD), 1 for Player 1 (right HUD).",
                },
                "reasoning": {
                    "type": "string",
                    "description": "Concise poker reasoning based on board, betting line, and tells.",
                },
            },
            "required": ["winner", "reasoning"],
            "additionalProperties": False,
        },
    }
    response = client.messages.create(
        model=model,
        max_tokens=512,
        tools=[tool],
        tool_choice={"type": "tool", "name": "predict_winner"},
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": _encode_png(frame),
                        },
                    },
                    {
                        "type": "text",
                        "text": prompt
                        + "\nCall predict_winner with winner (0 or 1) and a brief reasoning.",
                    },
                ],
            }
        ],
    )
    for block in response.content:
        if (
            getattr(block, "type", None) == "tool_use"
            and block.name == "predict_winner"
        ):
            data = block.input
            return int(data["winner"]), str(data.get("reasoning", ""))
    raise RuntimeError("Model did not invoke predict_winner")


def evaluate_hands(
    *,
    dataset: Path | None = None,
    policy: str = "random",
    model: str | None = None,
    seed: int = 0,
) -> list[dict]:
    """Run a policy or vision model over every hand in the environment and grade deterministically."""
    kwargs = {"dataset": dataset} if dataset is not None else {}
    env = gym.make("Whim/PokerShowdown-v0", **kwargs).unwrapped
    rng = np.random.default_rng(seed)
    results = []

    for hand in env.hands:
        obs, info = env.reset(seed=seed, options={"hand": hand.id})
        if model is not None:
            provider, _, name = model.partition(":")
            if provider != "anthropic" or not name:
                raise ValueError(
                    "Model must be formatted as 'anthropic:<model-name>', e.g. anthropic:claude-sonnet-4-6"
                )
            guess, reasoning = predict_anthropic(name, obs, info["prompt"])
        elif policy == "player0":
            guess, reasoning = 0, "always Player 0"
        elif policy == "player1":
            guess, reasoning = 1, "always Player 1"
        elif policy == "random":
            guess, reasoning = int(rng.integers(2)), "uniform random baseline"
        else:
            raise ValueError(f"Unknown policy: {policy!r}")

        _, reward, _, _, verdict = env.step(guess)
        results.append(
            {
                "hand_id": hand.id,
                "title": hand.title,
                "predicted": guess,
                "predicted_name": verdict["predicted_name"],
                "winner": verdict["winner"],
                "winner_name": verdict["winner_name"],
                "score": int(reward),
                "success": verdict["success"],
                "reasoning": reasoning,
                "hand_ranks": verdict["hand_ranks"],
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=None, help="Optional custom dataset folder"
    )
    parser.add_argument(
        "--policy",
        choices=("random", "player0", "player1"),
        default="random",
        help="Offline baseline policy when --model is not given",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Vision model to evaluate, e.g. anthropic:claude-sonnet-4-6",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output", type=Path, default=None, help="Optional JSONL output path"
    )
    args = parser.parse_args()

    runs = evaluate_hands(
        dataset=args.dataset, policy=args.policy, model=args.model, seed=args.seed
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("".join(json.dumps(r) + "\n" for r in runs))

    wins = sum(r["score"] for r in runs)
    label = args.model or f"policy:{args.policy}"
    print(f"{label} · {wins}/{len(runs)} ({100 * wins / len(runs):.1f}%)")
    for r in runs:
        mark = "OK  " if r["success"] else "MISS"
        print(
            f"  [{mark}] {r['hand_id']:30} predicted {r['predicted_name']:14} winner {r['winner_name']}"
        )


if __name__ == "__main__":
    main()
