"""Put Record on its page: each side's clip, its answer, each model's title and the scores.

    python site/scripts/record.py          # the page's data
    python site/scripts/record.py clips    # and rebuild the clips from archive.org (needs ffmpeg)

A clip is the side's sound under a strip of the archive's photograph of that disc, cut above the
label so the title is not in the picture. Model answers are the VM attempts in
`evals/record-agent/` (`worlds/record/agent.py`): the first attempt on each side is shown, and
the score is the share of attempts that named the song.
"""

import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from worlds import record
from worlds.record import agent

DATA = ROOT / "site/src/data"
CLIPS = ROOT / "site/public/rl/inputs/record"
ASPECT = 4


def clips():
    CLIPS.mkdir(parents=True, exist_ok=True)
    for number, (*_, item, _) in enumerate(record.RECORDS):
        with tempfile.TemporaryDirectory() as folder:
            photo = Path(folder) / "disc.jpg"
            urllib.request.urlretrieve(f"https://archive.org/download/{item}/{item}.jpg", photo)
            side = record.SIDES / f"{number}.mp3"
            probe = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]
            seconds = subprocess.run([*probe, side], capture_output=True, text=True, check=True)
            strip = "crop=iw*0.8:iw*0.2:iw*0.1:ih*0.03,scale=1200:300,format=yuv420p"
            words = ["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", "2", "-i", photo]
            words += ["-i", side, "-vf", strip, "-c:v", "libx264", "-t", seconds.stdout.strip()]
            words += ["-tune", "stillimage", "-c:a", "aac", "-b:a", "64k"]
            words += ["-map_metadata", "-1", "-movflags", "+faststart", CLIPS / f"{number}.mp4"]
            subprocess.run([str(word) for word in words], check=True)


def main():
    if sys.argv[1:] == ["clips"]:
        clips()
    inputs = json.loads((DATA / "envInputs.json").read_text())
    runs = json.loads((DATA / "envRuns.json").read_text())
    rounds = [
        {
            "name": f"Record {number + 1}",
            "video": f"/rl/inputs/record/{number}.mp4",
            "correct": {
                "label": "The song on the record",
                "text": title,
                "detail": f"{performer}, {year}. archive.org/details/{item}",
            },
        }
        for number, (title, performer, year, item, _) in enumerate(record.RECORDS)
    ]
    runs["environments"].pop("record", None)
    for model in runs["models"]:
        slug = model["slug"]
        rows = [
            json.loads(file.read_text())
            for file in sorted((ROOT / "evals/record-agent").glob(f"*/{slug}-*/result.json"))
        ]
        rows = [row for row in rows if not row["other_tools"] and not row["blind"]]
        if not rows:
            continue
        for number, side in enumerate(rounds):
            first = next((row for row in rows if row["round"] == number), None)
            if first:
                side.setdefault("answers", {})[slug] = {
                    "text": first.get("said") or "(no title written)",
                    "won": first["score"] == 1,
                    "reason": first["reason"],
                }
        scores = [row["score"] for row in rows]
        runs["environments"].setdefault("record", {})[slug] = {
            "score": round(mean(scores), 4),
            "wins": sum(score == 1 for score in scores),
            "attempts": len(scores),
        }
        print(slug, scores)
    inputs["record"] = {
        "prompt": agent.PROMPT,
        "images": [],
        "total": 0,
        "aspect": ASPECT,
        "real": {
            "aspect": ASPECT,
            "sound": True,
            "href": "https://great78.archive.org/",
            "text": "One side of a 78 rpm record from the Internet Archive's Great 78 Project, with a strip of the archive's photograph of the disc.",
        },
        "rounds": rounds,
    }
    (DATA / "envInputs.json").write_text(json.dumps(inputs, indent=1, ensure_ascii=False) + "\n")
    (DATA / "envRuns.json").write_text(json.dumps(runs, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
