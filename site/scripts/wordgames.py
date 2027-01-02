"""Export One Hand and Codetalk for their pages.

    uv run --frozen --all-extras python site/scripts/wordgames.py

Reads the tools-off rows in `evals/codex/` and `evals/claude-code/` and writes
`site/src/data/wordgames.json` plus both scores in `site/src/data/envRuns.json`. One Hand
shows the Sudoku task (`letters sudoku`); every program is regraded by the environment and
must reproduce its saved score. Codetalk shows each model's six rounds, replayed the same way.
"""

import json
from pathlib import Path

import gymnasium as gym

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.codetalk import Codetalk, lines, plain, replay
from worlds.onehand import ALLOWED
from worlds.onehand.tasks import reference

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "site/src/data"
TASK = "sudoku"
ROWS = {
    "gpt-6.3-astra": "evals/codex/command-codex-gpt-6.3-astra.jsonl",
    "claude-fable-5-2": "evals/claude-code/command-claude_code-claude-fable-5-2.jsonl",
    "gpt-6.1-terra": "evals/codex/command-codex-gpt-6.1-terra.jsonl",
    "gemini-neon-low": "evals/neon/command-antigravity_strict-gemini-neon-low.jsonl",
}


def saved(slug, environment, variant):
    rows = [json.loads(line) for line in (ROOT / ROWS[slug]).read_text().splitlines()]
    kept = {}
    for row in rows:
        if row["environment"] == environment and row["variant"] == variant:
            kept[row["seed"]] = row
    return [kept[seed] for seed in sorted(kept)]


def summary(scores):
    return {
        "score": round(sum(scores) / len(scores), 4),
        "wins": sum(score == 1 for score in scores),
        "attempts": len(scores),
    }


def onehand():
    env = gym.make("Whim/OneHand-v0").unwrapped
    _, info = env.reset(seed=0, options={"task": TASK, "hand": "left"})
    answer = reference(TASK, "left")
    assert env.step(answer)[1] == 1
    runs, attempts = {}, {}
    for slug in ROWS:
        rows = saved(slug, "onehand", f"letters {TASK}")
        attempts[slug] = []
        for row in rows:
            program = row.get("program")
            if program is not None:
                env.reset(seed=row["seed"], options={"task": TASK, "hand": "left"})
                _, reward, _, _, verdict = env.step(program)
                assert reward == row["score"] and verdict["reason"] == row["reason"]
            attempts[slug].append(
                {
                    "won": row["score"] == 1,
                    "reason": row["reason"],
                    "program": program or "",
                }
            )
        runs[slug] = summary([row["score"] for row in rows])
    page = {
        "prompt": info["statement"],
        "allowed": "".join(sorted(ALLOWED["left"])),
        "reference": answer,
        "attempts": attempts,
    }
    return page, runs


def codetalk():
    runs, rounds = {}, {}
    for slug in ROWS:
        rows = saved(slug, "codetalk", "60s-8messages-2known")
        rounds[slug] = []
        # A provider that rejects the prompt leaves error rows: no round was played.
        rows = [row for row in rows if not row.get("error")]
        if not rows:
            continue
        for row in rows:
            said = row.get("said", {})
            texts = [
                said.get(seat, "")
                for seat in ("inventor", "speaker", "partner", "eavesdropper")
            ]
            reward, _ = replay(row["seed"], row["note_seconds"], *texts)
            assert reward == row["score"], (slug, row["seed"])
            env = Codetalk()
            env.reset(seed=row["seed"])
            coded, heard, guessed = (lines(text, env.count) for text in texts[1:])
            rounds[slug].append(
                {
                    "score": row["score"],
                    "reason": row["reason"].replace("eavesdropper", "guesser"),
                    "seconds": row["note_seconds"],
                    "note": texts[0],
                    "messages": [
                        {
                            "english": message,
                            "coded": coded[i],
                            "partner": heard[i],
                            "guesser": guessed[i],
                            "told": i in env.shown,
                            "partnerRight": plain(heard[i]) == message,
                            "guesserRight": plain(guessed[i]) == message,
                        }
                        for i, message in enumerate(env.messages)
                    ],
                }
            )
        runs[slug] = summary([row["score"] for row in rows])
    env = Codetalk()
    _, info = env.reset(seed=0)
    return {"prompt": extra.CODETALK_RULES.format(**info), "rounds": rounds}, runs


def main():
    hand, hand_runs = onehand()
    talk, talk_runs = codetalk()
    path = DATA / "wordgames.json"
    path.write_text(json.dumps({"onehand": hand, "codetalk": talk}, indent=2) + "\n")
    path = DATA / "envRuns.json"
    runs = json.loads(path.read_text())
    runs["environments"]["onehand"] = hand_runs
    runs["environments"]["codetalk"] = talk_runs
    path.write_text(json.dumps(runs, indent=2) + "\n")
    print(json.dumps({"onehand": hand_runs, "codetalk": talk_runs}, indent=1))


if __name__ == "__main__":
    main()
