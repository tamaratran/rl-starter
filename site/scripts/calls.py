"""Copy one saved attempt per model and environment into the site, call by call.

    uv run --frozen --extra bench python site/scripts/calls.py

For each tools-off environment page this writes `site/public/rl/calls/<env>/<model>.json`: the attempt's
score and, for every request in order, the text sent, the pictures sent and the model's reply.
The pictures are the saved files re-encoded as WebP, the same size in pixels, in
`site/public/rl/calls/pictures/`; the files as sent stay under `evals/<run>/replies/inputs/`.
For Last Alarm, replay the earlier screen-only actions to reconstruct each request.
"""

import hashlib
import json
import re
import shutil
from pathlib import Path

from PIL import Image

from worlds.alarm import LastAlarm, play

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site/public/rl/calls"
FOLDERS = [
    "grocery3d",
    "extra",
    "bench",
    "codex",
    "claude-code",
    "hotelreal",
    "bagsreal",
]
# Pages whose task is real footage show the attempts on it, not on the drawn version: these
# environments, and Cups rounds whose variant starts `real-`. Keysound shows the typed note.
REAL = {
    "lipread_real": "lipread",
    "retro_real": "retro",
    "cups_real": "cups",
    "bagsreal": "bags",
}
MODELS = {
    "gpt-6.3-astra": "gpt-6.3-astra",
    "fable-5-2": "claude-fable-5-2",
    "gpt-6.1-terra": "gpt-6.1-terra",
}


def attempts():
    """The first saved attempt that lists its requests, per environment and model."""
    found = {}
    for folder in FOLDERS:
        for path in sorted((ROOT / "evals" / folder).glob("*.jsonl")):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                slug = next(
                    (s for part, s in MODELS.items() if part in row.get("model", "")),
                    None,
                )
                if folder in (
                    "hotelreal",
                    "bagsreal",
                ):  # the runner saves the one request's hash
                    row["requests"] = [row["request_hash"]]
                if slug and row.get("requests"):
                    name = row["environment"]
                    if name == "grocery3d" and (
                        row.get("edition") != "people"
                        or row["variant"] != "8 lanes"
                        or row["seed"] != 0
                    ):
                        continue
                    shown = (row["variant"], row["seed"]) == ("100x150", 0)
                    if name == "maze" and not shown:
                        continue  # the page shows one maze; no reply on it, no calls
                    if name == "keysound" and row["variant"] != "note":
                        continue  # the page shows the typed note
                    if name == "cups" and str(row.get("variant")).startswith("real-"):
                        name = "cups_real"
                    old = found.get((name, slug))
                    # Cups shows the same real round for every model: the first by name.
                    if not old or (
                        name == "cups_real" and row["variant"] < old[1]["variant"]
                    ):
                        found[name, slug] = (ROOT / "evals" / folder, row)
    for key in [key for key in found if key[0] in REAL.values()]:
        del found[key]  # a drawn attempt never stands in for a missing real one
    for (name, slug), attempt in list(found.items()):
        if name in REAL:
            found[REAL[name], slug] = attempt
    return found


def alarm(saved):
    """Rebuild the room and the screen before applying the corresponding saved command."""
    env = LastAlarm()
    _, info = env.reset(seed=saved["seed"])
    steps = saved["story"][1:]
    calls = []
    for n, step in enumerate(steps):
        names = []
        for image in (env.photograph(), env.shown.convert("RGB")):
            names.append(f"{hashlib.sha256(image.tobytes()).hexdigest()[:16]}.webp")
            image.save(OUT / "pictures" / names[-1], quality=80)
        calls.append(
            {
                "prompt": play.prompt(info["statement"], steps[:n]),
                "pictures": names,
                "answer": step,
            }
        )
        env.step(json.dumps(step["call"]))
    score = env.verdict()["score"]
    assert score == saved["verdict"]["score"]
    return {"seed": saved["seed"], "score": score, "rebuilt": True, "calls": calls}


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "pictures").mkdir(parents=True)
    index = {}
    pages = set(
        re.findall(
            r"^    id: '(\w+)'",
            (ROOT / "site/src/data/worlds.ts").read_text(),
            re.MULTILINE,
        )
    )
    specs = json.loads((ROOT / "site/src/data/envSpecs.json").read_text())
    pages -= {key for key, spec in specs.items() if spec.get("agent")}
    for (name, slug), (folder, row) in sorted(attempts().items()):
        if name not in pages:
            continue
        calls = []
        for key in row["requests"]:
            sent = json.loads((folder / "replies/inputs" / f"{key}.json").read_text())
            reply = json.loads((folder / "replies" / f"{key}.json").read_text())
            pictures = [
                f"{Path(picture).stem[:16]}.webp" for picture in sent["pictures"]
            ]
            for picture, small in zip(sent["pictures"], pictures):
                if not (OUT / "pictures" / small).exists():
                    saved = Image.open(folder / "replies/inputs/pictures" / picture)
                    saved.save(OUT / "pictures" / small, quality=80)
            calls.append(
                {
                    "prompt": sent["prompt"],
                    "pictures": pictures,
                    "answer": reply.get("proposal"),
                }
            )
        keep = ("variant", "seed", "score", "reason")
        run = {k: row[k] for k in keep if k in row} | {"calls": calls}
        (OUT / name).mkdir(exist_ok=True)
        (OUT / name / f"{slug}.json").write_text(json.dumps(run) + "\n")
        index.setdefault(name, []).append(slug)
    for slug in sorted(MODELS.values()):
        path = ROOT / "evals/alarm-room" / f"{slug}-0.json"
        if path.exists():
            run = alarm(json.loads(path.read_text()))
            (OUT / "alarm").mkdir(exist_ok=True)
            (OUT / "alarm" / f"{slug}.json").write_text(json.dumps(run) + "\n")
            index.setdefault("alarm", []).append(slug)
    (ROOT / "site/src/data/envCalls.json").write_text(
        json.dumps(dict(sorted(index.items())), indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
