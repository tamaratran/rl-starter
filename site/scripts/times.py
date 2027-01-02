"""Export how long each model took per attempt on each site environment.

    python site/scripts/times.py

Writes `site/src/data/envTimes.json`: {env: {model slug: median seconds per attempt}}.
A time is only written when the saved rows it comes from reproduce the attempts and score
shown in `envRuns.json`, so a time never describes different runs from the score beside it.
"""

import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVALS = ROOT / "evals"
RUNS = ROOT / "site/src/data/envRuns.json"
OUT = ROOT / "site/src/data/envTimes.json"

# Site id -> environment names used in evals rows.
NAMES = {
    "bags": ["bags", "bagsreal", "bags_real"],
    "cups": ["cups", "cups_real"],
    "lipread": ["lipread_real", "lipread"],
    "retro": ["retro_real", "retro"],
    "earthquake": ["hotelquake", "earthquake"],
    "record": ["record"],
}
SKIP = ("antigravity", "blind", "replays", "replies", "fixed")


def rows(slug):
    """Saved rows for one model, grouped by (file, environment, variant)."""
    groups = defaultdict(list)
    for path in EVALS.rglob("*.jsonl"):
        if slug not in path.name and path.name != "runs.jsonl" or any(part in SKIP for part in path.parts):
            continue
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict) or "seconds" not in row or "score" not in row or "environment" not in row:
                continue
            if path.name == "runs.jsonl" and slug not in str(row.get("model", "")):
                continue
            groups[(str(path), row["environment"], str(row.get("variant")))].append(row)
    return groups


def agent():
    """Seconds for the VM attempts listed in agent-site.jsonl."""
    found = defaultdict(list)
    for line in (EVALS / "agent-site.jsonl").read_text().splitlines():
        row = json.loads(line)
        result = EVALS / row["run"] / "result.json"
        seconds = json.loads(result.read_text()).get("seconds") if result.exists() else None
        found[(row["env"], row["model"])].append(seconds)
    return {key: values for key, values in found.items() if all(v is not None for v in values)}


def main():
    runs = json.loads(RUNS.read_text())
    vm = agent()
    sealed = {json.loads(line)["env"] for line in (EVALS / "agent-site.jsonl").read_text().splitlines()} - {"grocery3d"}
    times = {}
    for model in runs["models"]:
        slug = model["slug"]
        groups = rows(slug)
        for env, shown in runs["environments"].items():
            run = shown.get(slug)
            if not run:
                continue
            if env in sealed:
                # VM scores: only the VM attempts themselves count, never an older tools-off row.
                if (env, slug) in vm:
                    times.setdefault(env, {})[slug] = round(statistics.median(vm[(env, slug)]), 1)
                continue
            by_file = defaultdict(list)
            # Keysound and Old Record are VM tasks whose attempts are saved as one folder each.
            found = [json.loads(p.read_text()) for p in sorted(EVALS.glob(f"{env}-agent/*/{slug}-*/result.json"))]
            if found:
                by_file[f"{env}-agent"].append(found)
            for (path, name, variant), group in groups.items():
                if name in NAMES.get(env, [env]):
                    by_file[path].append(group)
            match = None
            for path, variants in sorted(by_file.items()):
                for size in range(len(variants), 0, -1):
                    for chosen in itertools.combinations(variants, size):
                        flat = [row for group in chosen for row in group]
                        score = sum(row["score"] for row in flat) / len(flat)
                        if len(flat) == run["attempts"] and abs(score - run["score"]) < 0.005:
                            match = flat
                            break
                    if match:
                        break
                if match:
                    break
            if match:
                times.setdefault(env, {})[slug] = round(statistics.median(row["seconds"] for row in match), 1)
    OUT.write_text(json.dumps(times, indent=1, sort_keys=True) + "\n")
    for env in runs["environments"]:
        print(f"{env:16}", *(f"{times.get(env, {}).get(m['slug'], '-'):>8}" for m in runs["models"]))


if __name__ == "__main__":
    main()
