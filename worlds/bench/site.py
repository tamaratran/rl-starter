"""Turn graded attempts into the results table, the Pareto chart and the demo site."""

import argparse
import html
import itertools
import json
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = "https://github.com/tamaratran/rl-starter/tree/main/"
WORLDS = {
    "dockyard": (
        "Dockyard",
        "truckpark",
        "Reverse a tractor-trailer into the receiving bay.",
    ),
    "grocery": (
        "Grocery checkout",
        "worlds/grocery",
        "Find every eligible lane and join the fastest.",
    ),
    "hotel": (
        "Hotel checkout",
        "worlds/hotel",
        "Pack the guest gifts and anything included in the stay.",
    ),
    "cameraman": (
        "Cameraman",
        "worlds/cameraman",
        "Film six dancers to match the original shots.",
    ),
    "concert": (
        "Concert",
        "worlds/concert",
        "Reach a friend in the crowd before time runs out.",
    ),
    "pyraminx": (
        "Pyraminx",
        "worlds/pyraminx",
        "Solve four triangular faces with layer and tip twists.",
    ),
    "shop": ("Shop", "worlds/shop", "Compare, buy or cancel the right kettle."),
    "marble": ("Marble", "worlds/marble", "Settle a marble on the target."),
    "spacewalk": (
        "Spacewalk",
        "worlds/spacewalk",
        "Repair a panel and return before oxygen runs out.",
    ),
    "backwards": (
        "Backwards",
        "worlds/backwards",
        "Write a working Python function last character first.",
    ),
}
INK, MUTED, LINE, ACCENT = "#1c1b19", "#77736b", "#dedad2", "#c2410c"


def short(model):
    name = model.partition(":")[2]
    found = re.fullmatch(r"claude-([a-z]+)-(\d+)(?:-(\d+))?", name)
    if not found:
        found = re.fullmatch(r"gpt-([\d.]+)-([a-z]+)", name)
        return f"GPT-{found[1]} {found[2].title()}" if found else name
    family, major, minor = found.groups()
    return f"Claude {family.title()} {major}" + (f".{minor}" if minor else "")


def summarize(folder):
    """One entry per model. Every environment counts equally toward the score."""
    models = []
    for path in sorted(folder.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        wins, variants = defaultdict(list), defaultdict(lambda: defaultdict(list))
        for row in rows:
            wins[row["environment"]].append(row["score"])
            variants[row["environment"]][row["variant"]].append(row["score"])
        rates = {name: sum(scores) / len(scores) for name, scores in wins.items()}
        costs = [row["cost"] for row in rows if row.get("cost") is not None]
        models.append(
            {
                "model": rows[0]["model"],
                "name": short(rows[0]["model"]),
                "score": sum(rates.values()) / len(rates),
                "wins": sum(row["score"] for row in rows),
                "attempts": len(rows),
                "cost": sum(costs) / len(costs) if costs else None,
                "output_tokens": sum(row.get("output_tokens", 0) for row in rows)
                / len(rows),
                "failed_calls": sum("error" in row for row in rows),
                "environments": rates,
                "variants": {
                    name: {v: [sum(s), len(s)] for v, s in group.items()}
                    for name, group in variants.items()
                },
            }
        )
    priced = [m for m in models if m["cost"] is not None]
    for model in models:
        model["frontier"] = model in priced and not any(
            other["score"] >= model["score"]
            and other["cost"] <= model["cost"]
            and (other["score"], other["cost"]) != (model["score"], model["cost"])
            for other in priced
        )
    return sorted(models, key=lambda m: -m["score"])


def chart(models, width=760, height=420):
    """Score against cost per attempt on a log axis, with the frontier drawn as steps."""
    priced = [m for m in models if m["cost"]]
    left, right, top, bottom = 64, 28, 24, 56
    low = 10 ** _floor(min(m["cost"] for m in priced))
    high = 10 ** -_floor(1 / max(m["cost"] for m in priced))
    floor = max(0, int(min(m["score"] for m in priced) * 10 - 1) * 10)

    def x(cost):
        return left + (width - left - right) * _log(cost / low) / _log(high / low)

    def y(score):
        return top + (height - top - bottom) * (100 - score * 100) / (100 - floor)

    font = 'font-family="ui-sans-serif,system-ui,sans-serif"'
    out = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" {font} '
            f'font-size="13" role="img" aria-label="Score against cost per attempt">'
        ),
        f'<rect width="{width}" height="{height}" fill="#fbfaf7"/>',
    ]
    for mark in range(floor, 101, 10):
        out.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y(mark / 100):.1f}" y2="{y(mark / 100):.1f}" stroke="{LINE}"/>'
        )
        out.append(
            f'<text x="{left - 10}" y="{y(mark / 100) + 4:.1f}" text-anchor="end" fill="{MUTED}">{mark}%</text>'
        )
    tick = low
    while tick <= high * 1.001:
        label = f"${tick:.4f}".rstrip("0").rstrip(".")
        out.append(
            f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{top}" y2="{height - bottom}" stroke="{LINE}"/>'
        )
        out.append(
            f'<text x="{x(tick):.1f}" y="{height - bottom + 20}" text-anchor="middle" fill="{MUTED}">{label}</text>'
        )
        tick *= 10
    out.append(
        f'<text x="{(left + width - right) / 2}" y="{height - 12}" text-anchor="middle" fill="{INK}">Mean cost per attempt (USD, log scale)</text>'
    )
    out.append(
        f'<text transform="translate(16 {(top + height - bottom) / 2}) rotate(-90)" text-anchor="middle" fill="{INK}">Score</text>'
    )
    edge = sorted((m for m in priced if m["frontier"]), key=lambda m: m["cost"])
    steps = []
    for before, after in itertools.pairwise(edge):
        steps += [(after["cost"], before["score"]), (after["cost"], after["score"])]
    points = [(edge[0]["cost"], edge[0]["score"]), *steps, (high, edge[-1]["score"])]
    path = " ".join(f"{x(c):.1f},{y(s):.1f}" for c, s in points)
    out.append(
        f'<polyline points="{path}" fill="none" stroke="{ACCENT}" stroke-width="2"/>'
    )
    for place, model in enumerate(sorted(priced, key=lambda m: m["cost"])):
        px, py = x(model["cost"]), y(model["score"])
        fill = ACCENT if model["frontier"] else "#fbfaf7"
        out.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{fill}" stroke="{ACCENT if model["frontier"] else MUTED}" stroke-width="2"/>'
        )
        flip = px > width - 190
        out.append(
            f'<text x="{px + (-12 if flip else 12):.1f}" y="{py + (22 if place % 2 else -12):.1f}" '
            f'text-anchor="{"end" if flip else "start"}" fill="{INK}" font-weight="600">'
            f"{html.escape(model['name'])} · {model['score']:.0%}</text>"
        )
    out.append("</svg>")
    return "\n".join(out)


def _log(value):
    return math.log10(value)


def _floor(value):
    return math.floor(math.log10(value))


def money(cost):
    return "n/a" if cost is None else f"${cost:.4f}" if cost < 0.01 else f"${cost:.3f}"


def table(models):
    """The Markdown table shown in the README."""
    lines = [
        "| Model | Score | Wins | Cost per attempt | On the frontier |",
        "|---|---:|---:|---:|:---:|",
    ]
    for m in models:
        mark = "yes" if m["frontier"] else ""
        lines.append(
            f"| {m['name']} | {m['score']:.1%} | {m['wins']:.0f}/{m['attempts']} | {money(m['cost'])} | {mark} |"
        )
    return "\n".join(lines)


def best_line(top, name):
    rate = top["environments"].get(name, 0)
    return (
        f"Best: {html.escape(top['name'])} · {rate:.0%}"
        if rate
        else "No model has won yet"
    )


def page(models, svg):
    best = models[0]
    heads = "".join(
        f"<th>{html.escape(WORLDS[name][0].split()[0])}</th>" for name in WORLDS
    )
    body = ""
    for m in models:
        cells = ""
        for name in WORLDS:
            rate = m["environments"].get(name)
            detail = " · ".join(
                f"{v} {int(w)}/{n}" for v, (w, n) in m["variants"].get(name, {}).items()
            )
            shade = (
                f"background:rgba(194,65,12,{0.08 + 0.5 * rate:.2f})"
                if rate is not None
                else ""
            )
            cells += f'<td style="{shade}" title="{html.escape(detail)}">{"–" if rate is None else f"{rate:.0%}"}</td>'
        star = " ★" if m["frontier"] else ""
        body += f"<tr><th>{html.escape(m['name'])}{star}</th><td><b>{m['score']:.1%}</b></td><td>{money(m['cost'])}</td>{cells}</tr>"
    cards = ""
    for name, (title, folder, blurb) in WORLDS.items():
        pictures = (p for p in (ROOT / folder).glob("preview.*") if p.suffix != ".py")
        preview = next(pictures).relative_to(ROOT)
        top = max(models, key=lambda m: m["environments"].get(name, -1))
        cards += (
            f'<a class="card" href="{REPO}{folder}"><img loading="lazy" src="{preview}" alt="{title} preview">'
            f"<h3>{title}</h3><p>{blurb}</p>"
            f'<p class="best">{best_line(top, name)}</p></a>'
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Whimsical RL · model results and demos</title>
<style>
:root{{--ink:{INK};--muted:{MUTED};--line:{LINE};--accent:{ACCENT};--paper:#fbfaf7}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 ui-sans-serif,system-ui,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:56px 24px 96px}}
h1{{font:600 44px/1.1 ui-serif,Georgia,serif;margin:0 0 12px;letter-spacing:-.01em}}
h2{{font:600 26px/1.2 ui-serif,Georgia,serif;margin:64px 0 8px}}
.lede{{font-size:19px;max-width:62ch;margin:0}}.note{{color:var(--muted);max-width:72ch;font-size:15px}}
a{{color:var(--accent)}}svg{{width:100%;height:auto;border:1px solid var(--line);border-radius:8px;margin-top:16px}}
.scroll{{overflow-x:auto;margin-top:16px}}table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{padding:9px 7px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}}
th:first-child{{text-align:left}}thead th{{color:var(--muted);font-weight:500}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:20px;margin-top:20px}}
.card{{display:block;color:inherit;text-decoration:none;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:#fff}}
.card:hover{{border-color:var(--accent)}}.card img{{width:100%;aspect-ratio:16/10;object-fit:contain;display:block;background:#1f1f1f}}
.card h3{{margin:14px 16px 2px;font-size:17px}}.card p{{margin:0 16px 8px;color:var(--muted);font-size:14px}}
.card .best{{color:var(--accent);margin-bottom:16px}}
pre{{background:#fff;border:1px solid var(--line);border-radius:8px;padding:16px;overflow-x:auto;font-size:13.5px}}
</style></head><body><main>
<h1>Whimsical RL</h1>
<p class="lede">Ten small simulated worlds behind one Gymnasium interface. A model sees one image, submits one plan, and the simulator grades it. {html.escape(best["name"])} leads at {best["score"]:.1%}.</p>

<h2>Score against cost</h2>
<p class="note">Score is the win rate averaged over the ten environments, each counted equally. Cost is the mean list-price spend per attempt. Filled points are on the Pareto frontier: no other model is both cheaper and better.</p>
{svg}

<h2>Results by environment</h2>
<p class="note">Each model plays the same {models[0]["attempts"]} attempts: three seeds for each of 18 task variants, plus 12 Backwards exercises written forward and reversed. ★ marks the frontier. Hover a cell for its variants.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Score</th><th>Cost</th>{heads}</tr></thead><tbody>{body}</tbody></table></div>

<h2>Demos</h2>
<p class="note">Each preview is rendered by code from a graded episode. Open a card for the environment's rules and commands.</p>
<div class="grid">{cards}</div>

<h2>Run your own model</h2>
<pre>uv run --frozen --all-extras python -m worlds.bench.run anthropic:claude-sonnet-5-5
uv run --frozen --all-extras python -m worlds.bench.run "command:python my_harness.py"
uv run --frozen --all-extras python -m worlds.bench.site</pre>
<p class="note">Any model or harness that can read a prompt and an image and return JSON can play. See the <a href="{REPO.replace("/tree/main/", "")}#run-any-model-or-harness">README</a>.</p>
</main></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "evals/bench")
    args = parser.parse_args()
    models = summarize(args.results)
    svg = chart(models)
    (args.results / "results.json").write_text(json.dumps(models, indent=1) + "\n")
    (args.results / "pareto.svg").write_text(svg + "\n")
    (args.results / "results.md").write_text(table(models) + "\n")
    (ROOT / "index.html").write_text(page(models, svg))
    readme = ROOT / "README.md"
    before, _, rest = readme.read_text().partition("<!-- results -->")
    readme.write_text(
        f"{before}<!-- results -->\n{table(models)}\n<!-- /results -->{rest.partition('<!-- /results -->')[2]}"
    )
    print(table(models))


if __name__ == "__main__":
    main()
