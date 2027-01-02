"""Build the Penread page's rounds from the saved attempts.

    python site/scripts/penread.py [folder of the dataset's muted files]

Every clip becomes a film in `site/public/rl/inputs/penread/`: with the dataset's files at hand
(laid out as in `worlds/penread/clips/clips.json`, or all in one folder), the source footage at 720x1280 and its own 30
frames per second; without them, the exact frames sent to the model at the rate the prompt
states. The call-by-call section always shows the frames as sent. Each also gets an entry under
`penread.rounds` in
`site/src/data/envInputs.json` with the prompt, the word written and what each model answered.
Run this with the project's Python so `worlds` can be imported.
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from worlds.penread import listed

OUT = ROOT / "site/public/rl/inputs/penread"
INPUTS = ROOT / "site/src/data/envInputs.json"
RUNS_FILE = ROOT / "site/src/data/envRuns.json"
RUNS = {
    "gpt-6.3-astra": "evals/codex/command-codex-gpt-6.3-astra.jsonl",
    "claude-fable-5-2": "evals/claude-code/command-claude_code-claude-fable-5-2.jsonl",
    "gpt-6.1-terra": "evals/codex/command-codex-gpt-6.1-terra.jsonl",
    "gemini-neon-low": "evals/neon/command-antigravity_strict-gemini-neon-low.jsonl",
}


def rows():
    """Each clip's saved row per model, by seed."""
    found = {}
    for slug, path in RUNS.items():
        for line in (ROOT / path).read_text().splitlines():
            row = json.loads(line)
            if row["environment"] == "penread" and row.get("requests"):
                found.setdefault(row["seed"], {})[slug] = (ROOT / path).parent, row
    return found


def film(folder, sent, rate, target):
    """Encode the saved pictures, in the order sent, as an H.264 clip."""
    with tempfile.TemporaryDirectory() as scratch:
        for number, picture in enumerate(sent["pictures"]):
            saved = Image.open(folder / "replies/inputs/pictures" / picture)
            saved.convert("RGB").save(Path(scratch) / f"{number:04d}.png")
        command = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(rate)]
        command += ["-i", f"{scratch}/%04d.png", "-c:v", "libx264"]
        command += ["-pix_fmt", "yuv420p", "-crf", "26", str(target)]
        subprocess.run(command, check=True)
    return saved.width / saved.height


def sharp(source, target):
    """The source footage, scaled for the page, without sound."""
    command = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(source), "-an"]
    command += [
        "-vf",
        "scale=720:1280",
        "-r",
        "30",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
    ]
    command += ["-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart"]
    subprocess.run([*command, "-map_metadata", "-1", str(target)], check=True)


def main():
    sources = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    OUT.mkdir(parents=True, exist_ok=True)
    rounds, seen = [], {}
    for seed, saved in sorted(rows().items()):
        clip = listed()[seed]
        folder, row = saved["gpt-6.3-astra"]
        sent = json.loads(
            (folder / "replies/inputs" / f"{row['requests'][0]}.json").read_text()
        )
        rate = int(re.search(r"(\d+) per second", sent["prompt"]).group(1))
        aspect = film(folder, sent, rate, OUT / f"round{seed + 1}.mp4")
        if sources:
            source = (
                sources / clip["source"]
            )  # the dataset's own layout, or a flat folder
            if not source.exists():
                source = sources / source.name
            sharp(source, OUT / f"round{seed + 1}.mp4")
        seen[clip["style"]] = seen.get(clip["style"], 0) + 1
        rounds.append(
            {
                "name": f"{clip['style'].capitalize()} {seen[clip['style']]}",
                "prompt": sent["prompt"],
                "total": len(sent["pictures"]),
                "video": f"/rl/inputs/penread/round{seed + 1}.mp4",
                "aspect": round(aspect, 4),
                "answers": {
                    slug: {
                        "text": row.get("named", "(no word)"),
                        "won": row["score"] == 1.0,
                        "reason": row["reason"],
                    }
                    for slug, (_, row) in saved.items()
                },
                "correct": {"label": "The correct answer", "text": clip["word"]},
            }
        )
    inputs = json.loads(INPUTS.read_text())
    inputs["penread"] = {"images": [], **rounds[0], "rounds": rounds}
    INPUTS.write_text(json.dumps(inputs, indent=1, ensure_ascii=False) + "\n")
    runs = json.loads(RUNS_FILE.read_text())
    runs["environments"]["penread"] = {}
    for slug in RUNS:
        wins = sum(each["answers"][slug]["won"] for each in rounds)
        runs["environments"]["penread"][slug] = {
            "score": round(wins / len(rounds), 4),
            "wins": wins,
            "attempts": len(rounds),
        }
    RUNS_FILE.write_text(json.dumps(runs, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
