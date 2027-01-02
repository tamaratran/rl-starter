"""Build the Cups page's real rounds from the saved attempts.

    python site/scripts/cups.py

Every real round becomes a clip made of the exact frames sent to the model, at the rate the
prompt states, in `site/public/rl/inputs/cups/`, and an entry under `cups.rounds` in
`site/src/data/envInputs.json` with the prompt and what each model answered.
"""

import json
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site/public/rl/inputs/cups"
RUNS = {
    "gpt-6.3-astra": "evals/codex/command-codex-gpt-6.3-astra.jsonl",
    "claude-fable-5-2": "evals/claude-code/command-claude_code-claude-fable-5-2.jsonl",
    "gpt-6.1-terra": "evals/codex/command-codex-gpt-6.1-terra.jsonl",
    "gemini-neon-low": "evals/neon/command-antigravity_strict-gemini-neon-low.jsonl",
}
NAMES = {
    "real-cat-r1": "Metal cups, cat 1",
    "real-cat-r2": "Metal cups, cat 2",
    "real-cat-r3": "Metal cups, cat 3",
    "real-cup-shuffle-0": "Dog treat, 3 cups",
    "real-cup-shuffle-1": "Dog treat, 3 cups again",
    "real-cup-shuffle-2": "Dog treat, 4 cups",
    "real-cup-shuffle-3": "Dog treat, 5 cups",
    "real-cup-shuffle-4": "Styrofoam cups",
    "real-cup-shuffle-5": "Walnut shells",
}


def rounds():
    """Each real round's saved row per model, keyed in the order of NAMES."""
    found = {name: {} for name in NAMES}
    for slug, path in RUNS.items():
        for line in (ROOT / path).read_text().splitlines():
            row = json.loads(line)
            variant = str(row.get("variant"))
            if row["environment"] == "cups_real":
                variant = f"{variant}-{row['seed']}"
            if variant in found and row.get("requests"):
                found[variant][slug] = (ROOT / path).parent, row
    return found


def film(folder, sent, rate, target):
    """Encode the saved pictures, in the order sent, as an H.264 clip."""
    with tempfile.TemporaryDirectory() as scratch:
        for number, picture in enumerate(sent["pictures"]):
            saved = Image.open(folder / "replies/inputs/pictures" / picture)
            saved.convert("RGB").save(Path(scratch) / f"{number:04d}.png")
        command = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(rate)]
        command += ["-i", f"{scratch}/%04d.png", "-vf", "scale=iw*2:ih*2:flags=lanczos"]
        command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", str(target)]
        subprocess.run(command, check=True)
    return saved.width / saved.height


def main():
    listed = []
    for number, (variant, saved) in enumerate(rounds().items(), 1):
        folder, row = saved["gpt-6.3-astra"]
        key = row["requests"][0]
        sent = json.loads((folder / "replies/inputs" / f"{key}.json").read_text())
        rate = int(re.search(r"(\d+) per second", sent["prompt"]).group(1))
        aspect = film(folder, sent, rate, OUT / f"round{number}.mp4")
        answers = {}
        for slug, (_, row) in saved.items():
            answers[slug] = {
                "text": f"Place {row['picked']}",
                "won": row["score"] == 1.0,
                "reason": row["reason"],
            }
        listed.append(
            {
                "name": NAMES[variant],
                "prompt": sent["prompt"],
                "total": len(sent["pictures"]),
                "video": f"/rl/inputs/cups/round{number}.mp4",
                "aspect": round(aspect, 4),
                "answers": answers,
            }
        )
    path = ROOT / "site/src/data/envInputs.json"
    inputs = json.loads(path.read_text())
    inputs["cups"] = {"images": [], **listed[0], "rounds": listed}
    path.write_text(json.dumps(inputs, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
