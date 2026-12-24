"""Evaluate offline baselines or multi-turn vision models on Whim/PokerShowdown-v0.

When evaluating a vision model (``--policy anthropic``), all consecutive hands
from the same match are played in **one continuous multi-turn conversation**:

1. The model sees Hand ``t``'s masked eight-frame real-broadcast storyboard
   (players' faces, expressions, body language, board, and betting action) with
   hole cards and equity redacted.
2. It predicts Player 0 or Player 1 via the forced ``predict_winner`` tool.
3. After ``env.step(action)``, the real unmasked showdown reveal image, actual
   hole cards, and outcome are appended to the same conversation so the model
   can refine its behavioral profile of each player before Hand ``t+1``.
"""

import argparse
import base64
import io
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

from . import PokerShowdown

PREDICT_TOOL = {
    "name": "predict_winner",
    "description": "Predict which player wins the poker showdown before hole cards are revealed.",
    "input_schema": {
        "type": "object",
        "properties": {
            "winner": {
                "type": "integer",
                "enum": [0, 1],
                "description": "0 for Player 0 (left), 1 for Player 1 (right).",
            },
            "reasoning": {
                "type": "string",
                "description": "Concise read citing facial expressions, body language, betting line, and prior hands.",
            },
            "profile_notes": {
                "type": "string",
                "description": "Updated behavioral profile notes on each player's tells and tendencies so far.",
            },
        },
        "required": ["winner", "reasoning"],
    },
}

SYSTEM_PROMPT = (
    "You are a high-stakes live poker broadcast analyst watching consecutive hands "
    "from the same heads-up match. Hole cards, win probabilities, and outs are "
    "redacted until showdown. Use both the betting line / board texture AND the "
    "players' faces, eye contact, posture, hand gestures, and body language — plus "
    "your running profile of how each player acted in earlier revealed hands — to "
    "predict who wins each showdown. Always respond via the `predict_winner` tool."
)


def _encode_jpeg_array(frame: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=88)
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


def _encode_jpeg_path(path: str | Path) -> str:
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, format="JPEG", quality=88)
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


def _hand_prompt(info: dict) -> str:
    """Only what the picture cannot say. The board, the betting and the commentary are left out:
    with them a model that never saw the picture picked 13 of 16 winners."""
    return (
        f"Hand {info['hand_index'] + 1} of {info['num_hands']}. "
        "Player 0 is the left name plate and player 1 the right one.\n\n"
        "Inspect the masked broadcast storyboard: eight frames of the hand in time order, "
        "numbered, two per row (faces, expressions, posture, betting progression). "
        "Predict who wins the showdown (0 or 1)."
    )


def _reveal_feedback(reveal: dict) -> list[dict]:
    p0_cards = " ".join(reveal["hole_cards"][0])
    p1_cards = " ".join(reveal["hole_cards"][1])
    verdict = "CORRECT" if reveal["correct"] else "WRONG"
    text = (
        f"Showdown Reveal for Hand {reveal['hand_index'] + 1}: {verdict}.\n"
        f"Winner: Player {reveal['winner']} ({reveal['winner_name']})\n"
        f"Actual Hole Cards: Player 0 = [{p0_cards}] ({reveal['hand_ranks'][0]}), "
        f"Player 1 = [{p1_cards}] ({reveal['hand_ranks'][1]})\n"
        "Update your mental profile of each player's tells and tendencies before the next hand."
    )
    blocks: list[dict] = []
    if reveal.get("revealed_image") and Path(reveal["revealed_image"]).exists():
        blocks.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": _encode_jpeg_path(reveal["revealed_image"]),
                },
            }
        )
    blocks.append({"type": "text", "text": text})
    return blocks


def evaluate_hands(
    *,
    dataset: Path | None = None,
    policy: str = "random",
    model: str | None = None,
    seed: int = 0,
) -> list[dict]:
    """Run a full consecutive-hand session and return per-hand results."""
    env = PokerShowdown(dataset=dataset)
    rng = random.Random(seed)
    obs, info = env.reset(seed=seed)

    client = None
    messages: list[dict] = []
    if policy == "anthropic":
        import anthropic

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for --policy anthropic")
        client = anthropic.Anthropic(api_key=api_key)
        model = (model or "claude-sonnet-4-6").removeprefix("anthropic:")

    results: list[dict] = []
    terminated = False
    session = None
    while not terminated:
        if info["session_id"] != session:
            # A new match is a new conversation: reveals of other opponents are not carried over.
            session, messages = info["session_id"], []
        hand_id = info["hand_id"]
        hand_index = info["hand_index"]
        reasoning = ""
        profile_notes = ""

        if policy == "random":
            pred = rng.randint(0, 1)
            reasoning = "random baseline"
        elif policy == "always0":
            pred = 0
            reasoning = "always pick Player 0"
        elif policy == "always1":
            pred = 1
            reasoning = "always pick Player 1"
        elif policy == "caller":
            # Pick whoever called the river bet; a coin on hands that were checked down.
            line = env._by_id[hand_id].river_line
            pred = {"BC": 1, "CB": 0}.get(line, rng.randint(0, 1))
            reasoning = f"river line {line}"
        elif policy == "anthropic":
            assert client is not None and model is not None
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": _encode_jpeg_array(obs),
                            },
                        },
                        {"type": "text", "text": _hand_prompt(info)},
                    ],
                }
            )
            resp = client.messages.create(
                model=model,
                max_tokens=512,
                system=SYSTEM_PROMPT,
                tools=[PREDICT_TOOL],
                tool_choice={
                    "type": "tool",
                    "name": "predict_winner",
                    "disable_parallel_tool_use": True,
                },
                messages=messages,
            )
            tool_uses = [
                b for b in resp.content if getattr(b, "type", None) == "tool_use"
            ]
            tool_use = tool_uses[0]
            pred = int(tool_use.input["winner"])
            reasoning = str(tool_use.input.get("reasoning", ""))
            profile_notes = str(tool_use.input.get("profile_notes", ""))
            messages.append({"role": "assistant", "content": resp.content})
        else:
            raise ValueError(f"Unknown policy: {policy!r}")

        obs, reward, terminated, _truncated, info = env.step(pred)
        reveal = info["last_reveal"]

        if policy == "anthropic":
            # Feed the true unmasked showdown reveal back into the SAME conversation
            # so the model builds a player profile across consecutive hands, replying
            # to every tool_use block so Anthropic never rejects an unanswered ID.
            tool_results = [
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": (
                        _reveal_feedback(reveal)
                        if idx == 0
                        else "Ignored extra tool call; only the first prediction is scored."
                    ),
                }
                for idx, block in enumerate(tool_uses)
            ]
            messages.append({"role": "user", "content": tool_results})

        results.append(
            {
                "hand_index": hand_index,
                "hand_id": hand_id,
                "predicted": pred,
                "winner": reveal["winner"],
                "correct": reveal["correct"],
                "reward": reward,
                "reasoning": reasoning,
                "profile_notes": profile_notes,
            }
        )

    env.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy",
        choices=("random", "always0", "always1", "caller", "anthropic"),
        default=None,
        help="Policy to run (defaults to 'anthropic' when --model is set, else 'random')",
    )
    parser.add_argument("--model", default=None, help="Model ID for --policy anthropic")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    policy = args.policy or ("anthropic" if args.model else "random")
    if args.model and policy != "anthropic":
        parser.error(f"--model cannot be used with --policy {policy}")

    results = evaluate_hands(
        dataset=args.dataset,
        policy=policy,
        model=args.model,
        seed=args.seed,
    )
    correct = sum(1 for r in results if r["correct"])
    total = len(results)
    for r in results:
        mark = "OK  " if r["correct"] else "MISS"
        print(
            f"[{mark}] Hand {r['hand_index'] + 1} {r['hand_id']:28s} "
            f"pred={r['predicted']} winner={r['winner']}  {r['reasoning']}"
        )
    print(f"\nSession score: {correct}/{total} ({100 * correct / total:.1f}%)")


if __name__ == "__main__":
    main()
