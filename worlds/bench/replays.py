"""Render what each benchmarked model did: one video per model and task variant.

    python -m worlds.bench.replays

Each video replays the saved actions of the first seed in a fresh simulator, and the replayed
grade must equal the saved one. Backwards has no video; its submissions are in the result files.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from html import escape
from pathlib import Path

from worlds.headless.movie import write_movie

from .run import SEEDS
from .site import short


def render(job):
    path, trace, score = job
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name("unchecked-" + path.name)
    grade = write_movie(draft, trace)
    if float(grade["score"]) != score:
        draft.unlink()
        raise ValueError(f"Replay disagreed with the saved grade: {path}")
    return draft.replace(path)


def collect(folder):
    """The videos to make, and for each task variant the result and video of every model."""
    jobs, table = [], {}
    for path in sorted(folder.glob("*.jsonl")):
        for row in map(json.loads, path.read_text().splitlines()):
            if "actions" not in row or row["seed"] != SEEDS[0]:
                continue
            name = f"{path.stem}/{row['environment']}-{row['variant']}.mp4"
            keep = ("environment", "seed", "options", "actions")
            trace = {k: row[k] for k in keep} | {"policy": short(row["model"])}
            trace |= {"world": row["world"]} if "world" in row else {}
            jobs.append((folder / "replays" / name, trace, row["score"]))
            cell = f"[{'won' if row['score'] else 'lost'}]({name})"
            column = short(row["model"]), path.stem
            table.setdefault((row["environment"], row["variant"]), {})[column] = cell
    return jobs, table


def index(table):
    models = sorted({model for cells in table.values() for model in cells})
    lines = [
        "# What each model did",
        "",
        (
            "One video per model and task variant, replayed from the saved actions of "
            "the first seed. Open `index.html` in this folder from a clone to watch them "
            "side by side. Rebuild them with `python -m worlds.bench.replays`."
        ),
        "",
        "| Environment | Variant | " + " | ".join(name for name, _ in models) + " |",
        "|---|---|" + "---|" * len(models),
    ]
    for (name, variant), cells in table.items():
        row = " | ".join(cells.get(model, "") for model in models)
        lines.append(f"| {name} | {variant} | {row} |")
    return "\n".join(lines) + "\n"


PAGE = """<!doctype html><meta charset="utf-8"><title>What each model did</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{font:15px system-ui,sans-serif;margin:24px;background:#faf9f6;color:#1c1b19}
table{border-collapse:collapse}th,td{padding:4px;text-align:left;vertical-align:top}
thead th{position:sticky;top:0;background:#faf9f6}video{width:300px;display:block}
.won{color:#15803d}.lost{color:#c2410c}</style><h1>What each model did</h1>
<p>Each model's first seed on every task variant, replayed from its saved actions.
Videos play while they are on screen.</p><table><thead><tr><th>Task</th>HEAD</tr></thead>
BODY</table><script>
const watch=new IntersectionObserver(seen=>seen.forEach(each=>
  each.isIntersecting?each.target.play():each.target.pause()));
document.querySelectorAll("video").forEach(video=>watch.observe(video));
</script>
"""


def gallery(table):
    """One page that plays every video, models across and task variants down."""
    models = sorted({model for cells in table.values() for model in cells})
    head = "".join(f"<th>{escape(name)}</th>" for name, _ in models)
    body = ""
    for (name, variant), cells in table.items():
        body += f"<tr><th>{escape(name)}<br>{escape(variant)}</th>"
        for model in models:
            verdict, _, link = cells.get(model, "[](").strip("[)").partition("](")
            body += f'<td><span class="{verdict}">{verdict}</span>' + (
                f'<video src="{escape(link)}" muted loop playsinline controls '
                'preload="none"></video></td>'
                if link
                else "</td>"
            )
        body += "</tr>\n"
    return PAGE.replace("HEAD", head).replace("BODY", body)


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--results", type=Path, default=Path("evals/bench"))
    args = parser.parse_args()
    jobs, table = collect(args.results)
    with ProcessPoolExecutor() as pool:
        made = list(pool.map(render, jobs))
    (args.results / "replays").mkdir(exist_ok=True)
    (args.results / "replays" / "README.md").write_text(index(table))
    (args.results / "replays" / "index.html").write_text(gallery(table))
    print(f"Wrote {len(made)} videos")


if __name__ == "__main__":
    main()
