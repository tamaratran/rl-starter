"""Export the Weigh carousel and scores from the three models' saved guesses.

uv run python site/scripts/weigh.py
"""

import json
import shutil
from pathlib import Path

from worlds.bench.extra import PLATE_GOAL

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"
RUNS = {
    "gpt-6.3-astra": "codex/command-codex-gpt-6.3-astra.jsonl",
    "claude-fable-5-2": "claude-code/command-claude_code-claude-fable-5-2.jsonl",
    "gpt-6.1-terra": "codex/command-codex-gpt-6.1-terra.jsonl",
    "gemini-neon-low": "neon/command-antigravity_strict-gemini-neon-low.jsonl",
}


def main():
    book = json.loads((ROOT / "worlds/weigh/book.json").read_text())
    grams = {plate["id"]: plate["grams"] for plate in book["plates"]}
    photos, scores = {}, {}
    for slug, path in RUNS.items():
        with (ROOT / "evals" / path).open() as log:
            rows = [r for r in map(json.loads, log) if r["environment"] == "weigh"]
        for row in sorted(rows, key=lambda r: r["seed"]):
            key = row["photo"]
            if row["grams"] != grams[key]:
                raise ValueError(f"Weight mismatch for {key}")
            photo = photos.setdefault(
                key, {"id": key, "grams": grams[key], "answers": {}}
            )
            if slug in photo["answers"]:
                raise ValueError(f"Duplicate guess for {key} by {slug}")
            off = row["off"]
            photo["answers"][slug] = {
                "text": f"{row['guess']:g} g",
                "won": row["score"] == 1,
                "reason": row["reason"],
                "note": f"{abs(off)}% {'over' if off > 0 else 'under'}"
                if off
                else "exact",
            }
        wins = sum(row["score"] == 1 for row in rows)
        scores[slug] = {
            "score": round(wins / len(rows), 4),
            "wins": wins,
            "attempts": len(rows),
        }

    if not photos or any(p["answers"].keys() != RUNS.keys() for p in photos.values()):
        raise ValueError("Expected the same Weigh plates for all three models")

    out = SITE / "public/rl/inputs/weigh"
    out.mkdir(parents=True, exist_ok=True)
    for key in photos:
        shutil.copyfile(ROOT / f"worlds/weigh/photos/{key}.jpg", out / f"{key}.jpg")
    shown = list(photos.values())
    first = shown[0]
    path = SITE / "src/data/envInputs.json"
    inputs = json.loads(path.read_text())
    inputs["weigh"] = {
        "prompt": PLATE_GOAL,
        "images": [f"/rl/inputs/weigh/{first['id']}.jpg"],
        "total": 1,
        "aspect": 4 / 3,
        "correct": {"label": "The correct answer", "text": f"{first['grams']} g"},
        "answers": first["answers"],
        "photos": shown,
    }
    path.write_text(json.dumps(inputs, indent=1, ensure_ascii=False) + "\n")
    path = SITE / "src/data/envRuns.json"
    runs = json.loads(path.read_text())
    runs["environments"]["weigh"] = scores
    path.write_text(json.dumps(runs, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
