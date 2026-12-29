"""Give every model card on the site the answer that model sent, including the ones that lost.

    python site/scripts/outputs.py

A card shows a clip or an answer. Where a model has neither in `site/src/data/envInputs.json`,
this copies its answer from its saved attempt in `site/public/rl/calls/<env>/<model>.json`
(written by `calls.py`), but only when that attempt is the round the page shows: the same
variant and seed as the other models' saved attempts. Nothing is invented: a model with no
saved attempt on the page's round keeps an empty card.

Keysound's answer key is the keys typed in the note, taken from the saved row in `evals/`.
"""

import json
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
EVALS = SITE.parent / "evals"
INPUTS = SITE / "src/data/envInputs.json"
RUNS = SITE / "src/data/envRuns.json"
CALLS = SITE / "public/rl/calls"


def words(value):
    if isinstance(value, dict):
        return " ".join(words(v) for v in value.values())
    if isinstance(value, list):
        return " ".join(words(v) for v in value)
    return str(value)


def main():
    inputs = json.loads(INPUTS.read_text())
    runs = json.loads(RUNS.read_text())
    slugs = [model["slug"] for model in runs["models"]]
    for name, page in inputs.items():
        if "rounds" in page:
            continue
        saved = {
            slug: json.loads(path.read_text())
            for slug in slugs
            if (path := CALLS / name / f"{slug}.json").exists()
        }
        shown = {(run.get("variant"), run.get("seed")) for run in saved.values()}
        if len(shown) != 1:
            continue
        for slug, run in saved.items():
            clip = page.get("outputs", {}).get(slug) or runs["environments"].get(
                name, {}
            ).get(slug, {}).get("video")
            # Timed Reply shows the first reply alongside the six-attempt clip.
            if name != "timedreply" and (clip or slug in page.get("answers", {})):
                continue
            sent = [words(call["answer"]) for call in run["calls"]]
            page.setdefault("answers", {})[slug] = {
                "text": ", then ".join(sent).strip() or "(empty reply)",
                "won": run["score"] == 1.0,
                "reason": run.get("reason", ""),
            }
            print(name, slug, page["answers"][slug]["text"][:60])
    rows = (
        EVALS / "claude-code/command-claude_code-claude-fable-5-2.jsonl"
    ).read_text()
    for row in map(json.loads, rows.splitlines()):
        if (row["environment"], row["variant"], row["seed"]) == ("keysound", "note", 0):
            inputs["keysound"]["correct"] = {
                "label": "The correct answer",
                "text": note(),
                "detail": "Graded key by key, typos and backspaces included (? is a punctuation mark, "
                "digit or return, < is a backspace; the laptop autocorrected “typibng” on screen): "
                + row["typed"],
            }
    INPUTS.write_text(json.dumps(inputs, indent=1, ensure_ascii=False) + "\n")


def note():
    """The Keysound note as it reads on screen in the clip, from the logged keys."""
    keys = json.loads((SITE.parent / "worlds/keysound/takes/note/keys.json").read_text())
    text = []
    for event in keys["events"]:
        if event["type"] != "keydown":
            continue
        if event["key"] == "Backspace":
            text.pop()
        else:
            text.append("\n" if event["key"] == "Enter" else event["key"])
    # macOS autocorrect fixed this typo on screen without a key press
    return "".join(text).replace("typibng", "typing")


if __name__ == "__main__":
    main()
