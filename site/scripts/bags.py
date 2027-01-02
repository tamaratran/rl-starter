"""Build the Bags page's rounds from the saved attempts on the real handbag pairs.

    python site/scripts/bags.py

Every attempt becomes a clip made of the exact frames sent to the model, at the rate the prompt
states, in `site/public/rl/inputs/bags/`, and an entry under `bags.rounds` in
`site/src/data/envInputs.json` with the prompt, the seller's answer and what each model said.
"""

import json
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "evals/bagsreal"
OUT = ROOT / "site/public/rl/inputs/bags"
MODELS = {
    "gpt-6.3-astra": "command-codex-gpt-6.3-astra.jsonl",
    "claude-fable-5-2": "command-claude_code-claude-fable-5-2.jsonl",
    "gpt-6.1-terra": "command-codex-gpt-6.1-terra.jsonl",
    "gemini-neon-low": "command-antigravity_strict-gemini-neon-low.jsonl",
}
NAMES = {
    "speedy-sep": "LV Speedy 1",
    "marmont": "Gucci Marmont",
    "lady-dior": "Lady Dior",
    "medallion": "Chanel Medallion",
    "kelly": "Hermès Kelly",
    "speedy-dec": "LV Speedy 2",
}


def film(sent, rate, target):
    """Encode the saved pictures, in the order sent, as an H.264 clip."""
    with tempfile.TemporaryDirectory() as scratch:
        for number, picture in enumerate(sent["pictures"]):
            saved = Image.open(RUNS / "replies/inputs/pictures" / picture)
            saved.convert("RGB").save(Path(scratch) / f"{number:04d}.png")
        command = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(rate)]
        command += ["-i", f"{scratch}/%04d.png", "-vf", "scale=1024:-2:flags=lanczos"]
        command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", str(target)]
        subprocess.run(command, check=True)
    return saved.width / saved.height


def main():
    rows = {}
    for slug, file in MODELS.items():
        for line in (RUNS / file).read_text().splitlines():
            row = json.loads(line)
            rows.setdefault((row["variant"], row["seed"]), {})[slug] = row
    for old in list(OUT.glob("*.jpg")) + list(OUT.glob("*.mp4")):
        old.unlink()
    listed = []
    for number, ((pair, swapped), saved) in enumerate(rows.items(), 1):
        row = saved["gpt-6.3-astra"]
        path = RUNS / "replies/inputs" / f"{row['request_hash']}.json"
        sent = json.loads(path.read_text())
        rate = int(re.search(r"(\d+) per second", sent["prompt"]).group(1))
        aspect = film(sent, rate, OUT / f"round{number}.mp4")
        listed.append(
            {
                "name": NAMES[pair] + (", swapped" if swapped else ""),
                "prompt": sent["prompt"],
                "total": len(sent["pictures"]),
                "video": f"/rl/inputs/bags/round{number}.mp4",
                "aspect": round(aspect, 4),
                "correct": {
                    "label": "The seller's answer",
                    "text": f"Fake: {row['fake']}",
                },
                "answers": {
                    slug: {
                        "text": f"Fake: {each['answer']}",
                        "won": each["score"] == 1.0,
                        "reason": each["reason"],
                    }
                    for slug, each in saved.items()
                },
            }
        )
    path = ROOT / "site/src/data/envInputs.json"
    inputs = json.loads(path.read_text())
    inputs["bags"] = {"images": [], **listed[0], "rounds": listed}
    path.write_text(json.dumps(inputs, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
