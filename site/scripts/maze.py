"""Write the three 100x150 mazes, the route that wins and each model's saved walk for the page.

    uv run python site/scripts/maze.py

Every walk is the letters the model submitted, as the benchmark stepped them (`worlds/bench/extra.py`).
The page draws them on the maze, so nothing here is a picture.
"""

import json
from pathlib import Path

import gymnasium as gym

import worlds  # noqa: F401
from worlds.maze.solver import solve

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "site/src/data/envInputs.json"
CELLS, SEEDS = (100, 150), (0, 1, 2)
SAVED = {
    "gpt-6.3-astra": "codex/command-codex-gpt-6.3-astra.jsonl",
    "claude-fable-5-2": "claude-code/command-claude_code-claude-fable-5-2.jsonl",
    "gpt-6.1-terra": "codex/command-codex-gpt-6.1-terra.jsonl",
    "gemini-neon-low": "neon/command-antigravity_strict-gemini-neon-low.jsonl",
}
LATE = "No answer within 15 minutes"


def rows(path):
    """The saved maze rows of this size, by seed."""
    found = {}
    for line in (ROOT / "evals" / path).read_text().splitlines():
        row = json.loads(line)
        if row.get("environment") == "maze" and row["variant"] == "100x150":
            found.setdefault(row["seed"], row)
    return found


def answer(path, row, env, prompt):
    if row.get("error"):
        return {"text": LATE, "won": False, "reason": row["reason"]}
    folder = (ROOT / "evals" / path).parent / "replies"
    key = row["request_hash"]
    assert json.loads((folder / "inputs" / f"{key}.json").read_text())["prompt"] == prompt
    said = json.loads((folder / f"{key}.json").read_text())["proposal"].get("walk")
    walk = said.strip().upper() if isinstance(said, str) else ""
    *_, verdict = env.step(walk[: env.action_space.max_length])
    assert (verdict["steps"], verdict["reason"]) == (row["steps"], row["reason"])
    steps = verdict["steps"]
    if not walk:
        text = "Submitted an empty walk"
    elif verdict["reason"].endswith("is not a move"):
        # A sentence, not a walk: its first letters are not drawn as steps.
        text = f"Wrote \u201c{said.strip()}\u201d instead of a walk"
        return {"text": text, "won": False, "reason": verdict["reason"]}
    else:
        text = f"{steps} step{'' if steps == 1 else 's'}, then {verdict['reason']}"
    return {
        "text": text,
        "won": verdict["success"],
        "reason": verdict["reason"],
        "walk": walk,
        "steps": steps,
    }


def main():
    inputs = json.loads(INPUTS.read_text())
    saved = {slug: rows(path) for slug, path in SAVED.items()}
    rounds = []
    for seed in SEEDS:
        make = lambda: gym.make("Whim/Maze-v0", rows=CELLS[0], cols=CELLS[1]).unwrapped  # noqa: E731
        env = make()
        drawing, info = env.reset(seed=seed)
        prompt = (
            f"{info['statement']} The drawing has {info['lines']} lines of {info['width']} "
            f"characters. Call submit_plan with the whole walk in `walk`.\n\n{drawing}"
        )
        route = solve(drawing)
        *_, verdict = env.step(route)
        assert verdict["success"] and verdict["steps"] == env.shortest
        answers = {}
        for slug, path in SAVED.items():
            env = make()
            env.reset(seed=seed)
            answers[slug] = answer(path, saved[slug][seed], env, prompt)
        rounds.append(
            {
                "name": f"Maze {seed + 1}",
                "prompt": prompt,
                "correct": {
                    "label": "The shortest walk that wins",
                    "text": f"Any walk from S to G that stays on open floor; the shortest, drawn here, is {len(route)} steps",
                    "walk": route,
                },
                "answers": answers,
            }
        )
        print(seed, len(route), {k: v["text"] for k, v in answers.items()})
    maze = inputs["maze"]
    assert maze["prompt"] == rounds[0]["prompt"]
    maze["correct"], maze["answers"] = rounds[0]["correct"], rounds[0]["answers"]
    del rounds[0]["prompt"]  # the page falls back to the one above
    maze["rounds"] = rounds
    INPUTS.write_text(json.dumps(inputs, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
