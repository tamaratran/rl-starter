"""Put Keysound's VM attempts on its page: prompt, each model's keys and the scores.

    python site/scripts/keysound.py

Reads each model's attempts in `evals/keysound-agent/` (`worlds/keysound/agent.py`): the first
is the one shown, and the score is the mean over all of them.
"""

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "site/src/data"
WIN = 0.9  # as `Whim/Keysound-v0`


def main():
    inputs = json.loads((DATA / "envInputs.json").read_text())
    runs = json.loads((DATA / "envRuns.json").read_text())
    page = inputs["keysound"]
    # No pictures are sent: the spectrograms were the tools-off runs' input.
    page.pop("aspect", None)
    page |= {"images": [], "total": 0}
    page["answers"] = {}
    for model in runs["models"]:
        slug = model["slug"]
        rows = [
            json.loads(file.read_text())
            for file in sorted((ROOT / "evals/keysound-agent").glob(f"*/{slug}-*/result.json"))
        ]
        rows = [row for row in rows if not row["other_tools"]]
        if not rows:
            continue
        first = rows[0]
        page["prompt"] = first["prompt"]
        page["correct"] = {"label": "The correct answer", "text": first["typed"]}
        page["answers"][slug] = {
            "text": first["heard"] or "(no keys written)",
            "won": first["score"] >= WIN,
            "reason": first["reason"],
        }
        scores = [row["score"] for row in rows]
        runs["environments"]["keysound"][slug] = {
            "score": round(mean(scores), 4),
            "wins": sum(score >= WIN for score in scores),
            "attempts": len(scores),
        }
        print(slug, scores)
    (DATA / "envInputs.json").write_text(json.dumps(inputs, indent=1, ensure_ascii=False) + "\n")
    (DATA / "envRuns.json").write_text(json.dumps(runs, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
