"""Copy one saved attempt per model and environment into the site, call by call.

    python site/scripts/calls.py

For each environment page this writes `site/public/rl/calls/<env>/<model>.json`: the attempt's
score and, for every request in order, the text sent, the pictures sent and the model's reply.
The pictures are the saved files re-encoded as WebP, the same size in pixels, in
`site/public/rl/calls/pictures/`; the files as sent stay under `evals/<run>/replies/inputs/`.

Jigsaw and Last Alarm runs saved the model's notes and actions but not the requests. Their calls
are rebuilt by playing the saved actions again, which draws the same screens and text, and are
marked `rebuilt`. Run this with the project's Python so `worlds` can be imported.
"""

import hashlib

import json
import re
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site/public/rl/calls"
FOLDERS = [
    "cameraman-v1/codex",
    "cameraman-v1/claude-code",
    "extra",
    "bench",
    "codex",
    "claude-code",
    "hotelreal",
    "bagsreal",
]
# Pages whose task is real footage show the attempts on it, not on the drawn version: these
# environments, and Cups rounds whose variant starts `real-`.
REAL = {
    "lipread_real": "lipread",
    "retro_real": "retro",
    "cups_real": "cups",
    "keysound_real": "keysound",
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
                if folder in ("hotelreal", "bagsreal"):  # the runner saves the one request's hash
                    row["requests"] = [row["request_hash"]]
                if slug and row.get("requests"):
                    name = row["environment"]
                    if name == "maze" and row["variant"] != "100x150":
                        continue  # the page shows the 100x150 maze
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


def picture(image):
    """Save a replayed screen, named by its pixels, and return the file name."""
    name = f"{hashlib.sha256(image.tobytes()).hexdigest()[:16]}.webp"
    if not (OUT / "pictures" / name).exists():
        image.save(OUT / "pictures" / name, quality=80)
    return name


def jigsaw(saved):
    import gymnasium as gym

    import worlds  # noqa: F401
    from worlds.jigsaw import play

    env = gym.make("Whim/Jigsaw-v0", pieces=saved["pieces"], picture=saved["picture"]).unwrapped
    screen, facts = env.reset(seed=saved["seed"])
    statement = facts.pop("statement")
    calls = []
    for n, turn in enumerate(saved["turns"]):
        calls.append(
            {
                "prompt": play.prompt(statement, saved["turns"][:n], facts, env.limit - env.drags),
                "pictures": [picture(Image.fromarray(screen))],
                "answer": {"notes": turn["notes"], "drags": turn["drags"]},
            }
        )
        for drag, event in zip(turn["drags"], turn["events"]):
            screen, *_, facts = env.step(drag)
            assert facts["event"] == event, "the saved drags no longer replay"
    assert facts["score"] == saved["verdict"]["score"]
    reason = f"{facts['largest']} of {saved['pieces']} pieces in the largest part"
    variant = f"{saved['pieces']} pieces, {saved['picture']}"
    return {"variant": variant, "seed": saved["seed"], "score": facts["score"], "reason": reason, "rebuilt": True, "calls": calls}  # fmt: skip


def alarm(saved):
    import gymnasium as gym

    import worlds  # noqa: F401
    from worlds.alarm import play

    env = gym.make("Whim/LastAlarm-v1").unwrapped
    _, info = env.reset(seed=saved["seed"])
    steps, calls, facts = saved["story"][1:], [], env.verdict()
    for n, step in enumerate(steps):
        calls.append(
            {
                "prompt": play.prompt(info["statement"], steps[:n]),
                "pictures": [picture(env.shown.convert("RGB"))],
                "answer": step,
            }
        )
        *_, facts = env.step(json.dumps(step["call"]))
    assert facts["score"] == saved["verdict"]["score"]
    return {"seed": saved["seed"], "score": facts["score"], "rebuilt": True, "calls": calls}


# Environments whose runs are one file per attempt: the file shown per model, and how to replay it.
REPLAYED = {
    "jigsaw": ("jigsaw/{slug}-24-0.json", jigsaw),
    "alarm": ("alarm/{slug}-0.json", alarm),
}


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
    for name, (file, replay) in REPLAYED.items():
        for slug in MODELS.values():
            path = ROOT / "evals" / file.format(slug=slug)
            if path.exists():
                (OUT / name).mkdir(exist_ok=True)
                run = replay(json.loads(path.read_text()))
                (OUT / name / f"{slug}.json").write_text(json.dumps(run) + "\n")
                index.setdefault(name, []).append(slug)
    (ROOT / "site/src/data/envCalls.json").write_text(
        json.dumps(dict(sorted(index.items())), indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
