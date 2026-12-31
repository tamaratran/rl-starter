"""Put Last Alarm's tools-off attempts on its page: prompt, pictures, clips, calls and scores.

    python site/scripts/alarm.py

Reads each model's five alarms in `evals/alarm-room/` (`worlds/alarm/play.py`). Every alarm is
replayed and must grade as saved. The first is the one filmed; the score is the mean of all five.
"""

import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))

import calls
from winning import raw, write

from worlds.alarm import LastAlarm, film, play, replay

DATA = ROOT / "site/src/data"
PUBLIC = ROOT / "site/public/rl"
SAVED = ROOT / "evals/alarm-room"


def main():
    inputs = json.loads((DATA / "envInputs.json").read_text())
    runs = json.loads((DATA / "envRuns.json").read_text())
    env = LastAlarm()
    _, info = env.reset(seed=0)
    (PUBLIC / "inputs/alarm").mkdir(parents=True, exist_ok=True)
    env.photograph().save(PUBLIC / "inputs/alarm/00.jpg", quality=88)
    env.shown.convert("RGB").save(PUBLIC / "inputs/alarm/01.jpg", quality=88)
    inputs["alarm"] |= {
        "prompt": play.prompt(info["statement"], []),
        "images": ["/rl/inputs/alarm/00.jpg", "/rl/inputs/alarm/01.jpg"],
        "total": 2,
        "hold": 2500,
    }
    (calls.OUT / "alarm").mkdir(parents=True, exist_ok=True)
    (PUBLIC / "models/alarm").mkdir(parents=True, exist_ok=True)
    for model in runs["models"]:
        slug, scores = model["slug"], []
        if not (SAVED / f"{slug}-0.json").exists():  # not run on the room yet
            runs["environments"]["alarm"].pop(slug, None)
            (PUBLIC / "models/alarm" / f"{slug}.mp4").unlink(missing_ok=True)
            (calls.OUT / "alarm" / f"{slug}.json").unlink(missing_ok=True)
            continue
        for seed in range(5):
            saved = json.loads((SAVED / f"{slug}-{seed}.json").read_text())
            actions = [json.dumps(step["call"]) for step in saved["story"][1:]]
            assert replay(seed, actions) == saved["verdict"], (slug, seed)
            scores.append(saved["verdict"]["score"])
            if seed == 0:
                shown = calls.alarm(saved)
                (calls.OUT / "alarm" / f"{slug}.json").write_text(
                    json.dumps(shown) + "\n"
                )
                pictures = raw(film.pictures(saved, model["name"]))
                write(slug, pictures, film.SIZE, film.FPS, look="scale=960:-2", crf=24)
                clip = ROOT / "site/public/rl/correct" / f"{slug}.mp4"
                clip.replace(PUBLIC / "models/alarm" / f"{slug}.mp4")
        runs["environments"]["alarm"][slug] = {
            "score": round(mean(scores), 4),
            "attempts": len(scores),
            "video": f"/rl/models/alarm/{slug}.mp4",
            "won": scores[0] == 1.0,
            "wins": sum(score == 1.0 for score in scores),
        }
        print(slug, scores)
    (DATA / "envInputs.json").write_text(
        json.dumps(inputs, indent=1, ensure_ascii=False) + "\n"
    )
    (DATA / "envRuns.json").write_text(
        json.dumps(runs, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
