"""Export the Geoguesser carousel from the three models' saved photo IDs."""

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"
RUNS = {
    "gpt-6.3-astra": "codex/command-codex-gpt-6.3-astra.jsonl",
    "claude-fable-5-2": "claude-code/command-claude_code-claude-fable-5-2.jsonl",
    "gpt-6.1-terra": "codex/command-codex-gpt-6.1-terra.jsonl",
    "gemini-neon-low": "neon/command-antigravity_strict-gemini-neon-low.jsonl",
}


def main():
    book = json.loads((ROOT / "worlds/geoguesser/book.json").read_text())
    by_id = {photo["id"]: photo for photo in book["photos"]}
    photos = {}
    for slug, path in RUNS.items():
        with (ROOT / "evals" / path).open() as log:
            rows = [r for r in map(json.loads, log) if r["environment"] == "geoguesser"]
        # Interleave living rooms, kitchens and bedrooms for each seed.
        for row in sorted(rows, key=lambda r: r["seed"]):
            key = row["photo"]
            original = by_id[key]
            if (row["variant"], row["country"]) != (
                original["room"],
                original["country"],
            ):
                raise ValueError(f"Photo metadata mismatch for {key}")
            photo = photos.setdefault(
                key,
                {
                    "id": key,
                    "room": original["room"].capitalize(),
                    "country": original["country"],
                    "answers": {},
                },
            )
            if slug in photo["answers"]:
                raise ValueError(f"Duplicate guess for {key} by {slug}")
            photo["answers"][slug] = {"text": row["guess"], "won": row["score"] == 1}

    if not photos or any(
        photo["answers"].keys() != RUNS.keys() for photo in photos.values()
    ):
        raise ValueError("Expected the same Geoguesser photos for all three models")

    out = SITE / "public/rl/inputs/geoguesser"
    out.mkdir(parents=True, exist_ok=True)
    for key in photos:
        shutil.copyfile(
            ROOT / f"worlds/geoguesser/photos/{key}.jpg", out / f"{key}.jpg"
        )
    path = SITE / "src/data/envInputs.json"
    inputs = json.loads(path.read_text())
    inputs["geoguesser"]["photos"] = list(photos.values())
    path.write_text(json.dumps(inputs, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
