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
SITE_EXCLUDED = frozenset(
    {"concert", "cups", "lipread", "voicelie", "keysound", "retro"}
)
# Core worlds whose demo card is superseded by a same-named 3D world.
CARDS_HIDDEN = frozenset({"dockyard", "grocery", "spacewalk"})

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
        "Write Python code in reverse.",
    ),
}

EXTRA_WORLDS = {
    "cups_real": (
        "Cups (Real Video)",
        "worlds/cups/clips",
        "Track a hidden object across real tabletop cup and walnut-shell shuffles with detached reveal keys.",
        "worlds/cups/real.py",
    ),
    "lipread_real": (
        "LipRead (Real Video)",
        "worlds/lipread/clips",
        "Read unscripted real speakers' lips from muted video with detached audio answer keys.",
        "worlds/lipread/real.py",
    ),
    "voicelie_real": (
        "VoiceLie (Real Audio)",
        "worlds/voicelie/clips",
        "Spot the lie in real unscripted interviews and Two Truths rounds with detached reveal audio.",
        "worlds/voicelie/real.py",
    ),
    "keysound_real": (
        "Keysound (Real Audio)",
        "worlds/keysound/clips",
        "Recover held-out keystrokes from real MacBook Pro iPhone and Zoom WAV recordings.",
        "worlds/keysound/real.py",
    ),
    "retro_real": (
        "Chess Retro (Real Video)",
        "worlds/retro/clips",
        "Reconstruct a legal opening reaching a real wooden chessboard with detached full-game video keys.",
        "worlds/retro/real.py",
    ),
    "cottagebowl_real": (
        "Cottage Bowl (Real Video)",
        "worlds/cottagebowl/real",
        "Put shuffled stills from three real cottage cheese bowl videos back in cooking order.",
        "worlds/cottagebowl/real.py",
    ),
    "sudoku": (
        "Variant Sudoku",
        "worlds/sudoku",
        "Solve a sparse 9×9 Sudoku with Anti-Knight, Killer Cages, Thermometers, and Kropki Dots.",
    ),
    "hotelquake": (
        "Hotel Room Earthquake",
        "worlds/hotelroom",
        "Pack a hotel room that may start to shake, graded unannounced on taking cover under the desk.",
        "worlds/hotelroom/quake.py",
    ),
    "sudoku1000": (
        "Sudoku 1000",
        "worlds/sudoku1000",
        "Fill blank cells of a 1000x1000 sudoku from the row, column and box through each.",
    ),
    "vinyl": (
        "Vinyl",
        "worlds/vinyl",
        "Name the notes of a tune from a close-up photo of the record's groove.",
    ),
    "longword": (
        "Longword",
        "worlds/longword",
        "Find the longest word a keyboard rule allows, on QWERTY and shuffled keyboards.",
    ),
    "onehand": (
        "One Hand",
        "worlds/onehand",
        "Write Python with only the left hand's letters and digits: no print, for, if, in or return.",
    ),
    "timedreply": (
        "Timed Reply",
        "worlds/timedreply",
        "Reply so that the whole request takes exactly 25 seconds, timed from outside.",
    ),
    "codetalk": (
        "Codetalk",
        "worlds/codetalk",
        "Invent a language in 60 seconds that a partner follows and an eavesdropper does not.",
    ),
    "geoguesser": (
        "Geoguesser",
        "worlds/geoguesser",
        "Name the country from one photo taken inside a real family's home.",
    ),
    "pandemic": (
        "Pandemic",
        "worlds/pandemic",
        "Coordinate a Medic and Scientist across 20 cities to cure all 4 diseases before outbreaks run out.",
    ),
    "cottagebowl": (
        "Cottage Bowl",
        "worlds/cottagebowl",
        "Cook, rest, prep, and layer two hot-and-cold cottage cheese bowls from visual cues.",
    ),
    "cottagebowl3d": (
        "Cottage Bowl 3D",
        "worlds/cottagebowl3d",
        "Walk a 3D kitchen and cook two cottage cheese bowls: fetch, sear, drain, chop and layer.",
    ),
    "alarm": (
        "Last Alarm",
        "worlds/alarm",
        "Wake to a weather alarm, read the hub's screen, and work out why nobody has written for years.",
    ),
    "concert3d": (
        "Concert",
        "worlds/concert3d",
        "Find a friend by their clothes in a 3D hall of 330 people, from eye level.",
    ),
    "dockyard3d": (
        "Dockyard",
        "worlds/dockyard3d",
        "Reverse a tractor-trailer into the bay in 3D using only the side mirrors.",
    ),
    "grocery3d": (
        "Grocery",
        "worlds/grocery3d",
        "Walk the checkout lanes in 3D and pick the fastest eligible register.",
    ),
    "spacewalk3d": (
        "Spacewalk",
        "worlds/spacewalk3d",
        "Navigate outside a 3D space station to repair a failed panel and return to the airlock.",
    ),
    "proofgame": (
        "Proof Game",
        "worlds/proofgame",
        "Solve a chess-book problem: find the one game that reaches the diagram in exactly the stated number of moves.",
    ),
    "store": (
        "Store",
        "worlds/store",
        "Browse a multi-page web store, pick the right options, and place the order.",
    ),
    "labyrinth": (
        "Labyrinth",
        "worlds/labyrinth",
        "Tilt a wooden labyrinth board to guide a marble past holes to the goal.",
    ),
    "labyrinth-line": (
        "Labyrinth Line",
        "worlds/labyrinth",
        "Tilt a wooden board to roll a marble along a painted line past the holes.",
    ),
    "rubik": (
        "Rubik's Cube",
        "worlds/rubik",
        "Unscramble an N×N×N Rubik's cube from rendered faces.",
    ),
    "mirror": (
        "Mirror Cube",
        "worlds/mirror",
        "Solve a shape-shifting 3×3 mirror cube where piece sizes replace colors.",
    ),
    "megaminx": (
        "Megaminx",
        "worlds/megaminx",
        "Solve a 12-faced dodecahedral twisty puzzle.",
    ),
    "pocket_cube": (
        "Pocket Cube",
        "worlds/pocket_cube",
        "Solve a scrambled 2×2×2 pocket cube in minimal turns.",
    ),
    "bags": (
        "Bags",
        "worlds/bags",
        "Match luggage across airport carousel frames.",
    ),
    "forgery": (
        "Forgery",
        "worlds/forgery",
        "Spot manipulated regions in paired images.",
    ),
    "maze": (
        "Maze",
        "worlds/maze",
        "Navigate a grid maze from text observations alone.",
    ),
    "eyeread": (
        "EyeRead",
        "worlds/eyeread",
        "Tell which page of a book someone is reading from a webcam clip of their eyes.",
    ),
    "poker": (
        "Poker Showdown",
        "worlds/poker",
        "Predict the showdown winner of a poker broadcast with hole cards hidden.",
    ),
}
INK, MUTED, LINE, ACCENT = "#1c1b19", "#77736b", "#dedad2", "#c2410c"
PAPER, PILL_BG, GRID = "#fbfaf7", "#efede7", "#cbc6bc"


def provider_style(model_id):
    """Color, label, and marker shape for a model provider, inspired by FrontierCode 2.0."""
    provider = model_id.partition(":")[0].lower()
    lower = model_id.lower()
    if provider == "anthropic" or "claude" in lower:
        return "Anthropic", "#EC6442", "triangle"
    if provider == "openai" or "gpt" in lower:
        return "OpenAI", "#5FC780", "circle"
    if provider in ("google", "gemini", "antigravity") or "gemini" in lower:
        return "Google", "#D9B635", "cross"
    if provider in ("command", "claude-code", "codex"):
        return "Custom harness", "#8E7CC3", "square"
    return "Other", "#64B5F6", "diamond"


def short(model):
    provider, _, rest = model.partition(":")
    rest = rest.strip()
    last = rest.split()[-1] if rest else ""
    found = re.fullmatch(r"claude-([a-z]+)-(\d+)(?:-(\d+))?", last)
    if found:
        family, major, minor = found.groups()
        name = f"Claude {family.title()} {major}" + (f".{minor}" if minor else "")
    elif found := re.fullmatch(r"gpt-([\d.]+)-([a-z]+)", last):
        name = f"GPT-{found[1]} {found[2].title()}"
    elif found := re.fullmatch(r"gemini-(?:(\d+(?:\.\d+)?)-)?([a-z]+)-([a-z]+)", last):
        ver, family, effort = found.groups()
        prefix = f"Gemini {ver} " if ver else "Gemini "
        name = f"{prefix}{family.title()} ({effort.title()})"
    else:
        name = rest
        if provider in ("claude-code", "codex", "antigravity") and rest:
            return f"{name} via {provider}"
        return name
    if provider in ("claude-code", "codex", "antigravity"):
        return f"{name} via {provider}"
    if last != rest:  # a command naming a model: keep its harness apart from the API
        name += f" via {harness(model)}"
    return name


def harness(model):
    """The program a command runs for a model: the word before the model's name."""
    provider, _, rest = model.partition(":")
    if provider in ("claude-code", "codex", "antigravity"):
        return provider
    program = rest.split()[-2]
    return Path(program).name.removesuffix(".py").rpartition(".")[2]


def model_slug(model):
    """Safe filename stem for a model or harness spec."""
    provider, _, rest = model.partition(":")
    words = rest.split()
    name = model
    if provider == "command" and len(words) > 1:
        name = f"command:{harness(model)}:{words[-1]}"
    return name.replace(":", "-").replace("/", "-").replace(" ", "-")


def summarize(folder, require_all_envs=False, exclude=()):
    """One entry per model. Every environment counts equally toward the score."""
    excluded = set(exclude)
    folders = [folder] if isinstance(folder, Path) else list(folder)
    grouped = defaultdict(list)
    for directory in folders:
        for path in sorted(directory.glob("*.jsonl")):
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row["environment"] not in excluded:
                        grouped[row["model"]].append(row)
    if require_all_envs and grouped:
        expected_envs = {
            row["environment"] for rows in grouped.values() for row in rows
        }
        grouped = {
            model_id: rows
            for model_id, rows in grouped.items()
            if {row["environment"] for row in rows} == expected_envs
        }
    models = []
    for model_id, rows in sorted(grouped.items()):
        wins, variants = defaultdict(list), defaultdict(lambda: defaultdict(list))
        for row in rows:
            wins[row["environment"]].append(row["score"])
            variants[row["environment"]][row["variant"]].append(row["score"])
        rates = {name: sum(scores) / len(scores) for name, scores in wins.items()}
        costs = [row["cost"] for row in rows if row.get("cost")]
        models.append(
            {
                "model": model_id,
                "name": short(model_id),
                "score": sum(rates.values()) / len(rates),
                "wins": sum(row["score"] for row in rows),
                "attempts": len(rows),
                "cost": sum(costs) / len(costs) if costs else None,
                "total_cost": sum(costs) if costs else None,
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
        dominators = (
            [
                other
                for other in priced
                if other["score"] >= model["score"]
                and other["cost"] <= model["cost"]
                and (other["score"], other["cost"]) != (model["score"], model["cost"])
            ]
            if model in priced
            else []
        )
        model["frontier"] = model in priced and not dominators
        if dominators:
            best_dom = max(dominators, key=lambda o: (o["score"], -o["cost"]))
            model["dominated_by"] = best_dom["name"]
        else:
            model["dominated_by"] = None
    return sorted(models, key=lambda m: -m["score"])


def _marker_svg(shape, px, py, color, frontier, r=5.5):
    """Render a provider-coded marker with a paper halo and optional frontier ring."""
    parts = []
    if frontier:
        parts.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r + 3.2:.1f}" fill="none" '
            f'stroke="{INK}" stroke-opacity="0.32" stroke-width="1.25"/>'
        )
    if shape == "circle":
        parts.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r + 1.5:.1f}" fill="{PAPER}"/>'
        )
        parts.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r:.1f}" fill="{color}"/>'
        )
    elif shape == "triangle":
        h = r * 1.25
        w = r * 1.15
        pts = f"{px:.1f},{py - h:.1f} {px + w:.1f},{py + h * 0.72:.1f} {px - w:.1f},{py + h * 0.72:.1f}"
        parts.append(
            f'<polygon points="{pts}" fill="{PAPER}" stroke="{PAPER}" stroke-width="3.2" stroke-linejoin="round"/>'
        )
        parts.append(f'<polygon points="{pts}" fill="{color}"/>')
    elif shape == "square":
        s = r * 1.7
        parts.append(
            f'<rect x="{px - s / 2 - 1.5:.1f}" y="{py - s / 2 - 1.5:.1f}" width="{s + 3:.1f}" '
            f'height="{s + 3:.1f}" rx="1.5" fill="{PAPER}"/>'
        )
        parts.append(
            f'<rect x="{px - s / 2:.1f}" y="{py - s / 2:.1f}" width="{s:.1f}" '
            f'height="{s:.1f}" rx="1" fill="{color}"/>'
        )
    elif shape == "diamond":
        d = r * 1.25
        pts = f"{px:.1f},{py - d:.1f} {px + d:.1f},{py:.1f} {px:.1f},{py + d:.1f} {px - d:.1f},{py:.1f}"
        parts.append(
            f'<polygon points="{pts}" fill="{PAPER}" stroke="{PAPER}" stroke-width="3.2" stroke-linejoin="round"/>'
        )
        parts.append(f'<polygon points="{pts}" fill="{color}"/>')
    else:  # cross
        d = r * 0.95
        d_path = (
            f"M{px - d:.1f},{py - d:.1f} L{px + d:.1f},{py + d:.1f} "
            f"M{px + d:.1f},{py - d:.1f} L{px - d:.1f},{py + d:.1f}"
        )
        parts.append(
            f'<path d="{d_path}" stroke="{PAPER}" stroke-width="5" stroke-linecap="round"/>'
        )
        parts.append(
            f'<path d="{d_path}" stroke="{color}" stroke-width="2.4" stroke-linecap="round"/>'
        )
    return "".join(parts)


def _rect_intersects(a, b, pad=5.0):
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


def _point_in_rect(px, py, rect, pad=11.0):
    return rect[0] - pad <= px <= rect[2] + pad and rect[1] - pad <= py <= rect[3] + pad


def _segment_near_rect(p1, p2, rect):
    """Approximate check whether a frontier segment passes through a pill rect."""
    for step in range(9):
        t = step / 8.0
        sx = p1[0] + (p2[0] - p1[0]) * t
        sy = p1[1] + (p2[1] - p1[1]) * t
        if rect[0] - 2 <= sx <= rect[2] + 2 and rect[1] - 2 <= sy <= rect[3] + 2:
            return True
    return False


def _place_pills(items, bounds, frontier_segments):
    """Place colored model pills with zero overlaps and subtle leader lines when offset."""
    min_x, min_y, max_x, max_y = bounds
    all_pts = [(it["px"], it["py"]) for it in items]
    placed = []
    # Place frontier points first so they get the cleanest anchor positions.
    order = sorted(
        range(len(items)),
        key=lambda i: (not items[i]["model"]["frontier"], -items[i]["model"]["score"]),
    )
    results = {}
    for idx in order:
        it = items[idx]
        px, py, pw, ph = it["px"], it["py"], it["pw"], it["ph"]
        is_frontier = it["model"]["frontier"]
        # Candidate offsets: (rx, ry, base_cost)
        candidates = [
            (px - pw - 12, py - ph - 6, 0 if is_frontier else 3),
            (px + 12, py - ph - 6, 1 if is_frontier else 2),
            (px + 13, py - ph / 2, 2),
            (px - pw - 13, py - ph / 2, 3),
            (px + 12, py + 10, 4 if is_frontier else 1),
            (px - pw - 12, py + 10, 5 if is_frontier else 2),
            (px - pw / 2, py - ph - 13, 3 if is_frontier else 5),
            (px - pw / 2, py + 14, 6 if is_frontier else 3),
            # Second ring for tight clusters
            (px + 22, py - ph - 20, 10),
            (px - pw - 22, py - ph - 20, 10),
            (px + 22, py + 24, 11),
            (px - pw - 22, py + 24, 11),
            (px - 10, py + 28, 12),
            (px + 12, py + 36, 13),
            (px - pw / 2, py - ph - 32, 12),
            (px - pw / 2, py + 32, 12),
            (px + 34, py - ph / 2, 13),
            (px - pw - 34, py - ph / 2, 13),
        ]
        best_rect = None
        best_score = float("inf")
        for rx, ry, base_cost in candidates:
            # Clamp gently inside bounds
            cx = max(min_x, min(rx, max_x - pw))
            cy = max(min_y, min(ry, max_y - ph))
            rect = (cx, cy, cx + pw, cy + ph)
            penalty = base_cost
            if cx != rx or cy != ry:
                penalty += 8
            for other in placed:
                if _rect_intersects(rect, other, pad=6.0):
                    penalty += 1000
            for j, (ox, oy) in enumerate(all_pts):
                if _point_in_rect(ox, oy, rect, pad=10.0 if j == idx else 12.0):
                    penalty += 500
            for seg in frontier_segments:
                if _segment_near_rect(seg[0], seg[1], rect):
                    penalty += 120
            # Slight distance tie-breaker
            nearest_x = max(rect[0], min(px, rect[2]))
            nearest_y = max(rect[1], min(py, rect[3]))
            dist = math.hypot(nearest_x - px, nearest_y - py)
            penalty += dist * 0.15
            if penalty < best_score:
                best_score = penalty
                best_rect = rect
        placed.append(best_rect)
        results[idx] = best_rect
    return results


def chart(models, width=820, height=470, title="Whimsical RL"):
    """Score against cost per attempt on a log axis in FrontierCode 2.0 style."""
    priced = [m for m in models if m["cost"]]
    if not priced:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'role="img" aria-label="Score against cost per attempt">'
            f'<rect width="{width}" height="{height}" fill="{PAPER}"/></svg>'
        )

    left, right, top, bottom = 58, 30, 74, 86
    low = 10 ** _floor(min(m["cost"] for m in priced))
    high = 10 ** -_floor(1 / max(m["cost"] for m in priced))
    if high <= low:
        high = low * 10

    min_pct = min(m["score"] for m in priced) * 100
    max_pct = max(m["score"] for m in priced) * 100
    floor = max(0, int(min_pct // 10 - 1) * 10)
    ceil = min(100, int((max_pct + 9.99) // 10) * 10)
    if ceil < 100 and max_pct > ceil - 4:
        ceil = min(100, ceil + 10)
    if ceil - floor < 20:
        ceil = min(100, floor + 20)
        if ceil - floor < 20:
            floor = max(0, ceil - 20)
    y_step = 10 if (ceil - floor) <= 60 else 20
    if floor % y_step != 0:
        floor = (floor // y_step) * y_step
    if ceil % y_step != 0:
        ceil = min(100, ((ceil + y_step - 1) // y_step) * y_step)

    def x(cost):
        return left + (width - left - right) * _log(cost / low) / _log(high / low)

    def y(score):
        return top + (height - top - bottom) * (ceil - score * 100) / (ceil - floor)

    font = 'font-family="ui-sans-serif,system-ui,-apple-system,sans-serif"'
    out = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" {font} '
            f'font-size="12" role="img" aria-label="{html.escape(title)} score against cost per attempt">'
        ),
        f'<rect width="{width}" height="{height}" fill="{PAPER}"/>',
    ]

    # Header: Title  [Score] vs [Cost ($)]
    title_x = width / 2
    title_text = html.escape(title)
    title_w = len(title) * 8.6
    total_w = title_w + 14 + 54 + 24 + 66
    cursor = title_x - total_w / 2
    out.append(
        f'<text x="{cursor:.1f}" y="30" fill="{INK}" font-size="16" font-weight="500">{title_text}</text>'
    )
    cursor += title_w + 14
    out.append(
        f'<rect x="{cursor:.1f}" y="13" width="54" height="24" rx="4" fill="{PILL_BG}"/>'
        f'<text x="{cursor + 27:.1f}" y="29.5" text-anchor="middle" fill="{INK}" font-size="14" font-weight="500">Score</text>'
    )
    cursor += 54 + 12
    out.append(
        f'<text x="{cursor:.1f}" y="29.5" text-anchor="middle" fill="{MUTED}" font-size="13">vs</text>'
    )
    cursor += 12
    out.append(
        f'<rect x="{cursor:.1f}" y="13" width="66" height="24" rx="4" fill="{PILL_BG}"/>'
        f'<text x="{cursor + 33:.1f}" y="29.5" text-anchor="middle" fill="{INK}" font-size="14" font-weight="500">Cost ($)</text>'
    )

    # Top-left Score (%) pill
    out.append(
        f'<rect x="{left - 44}" y="44" width="60" height="20" rx="3" fill="{PILL_BG}"/>'
        f'<text x="{left - 14}" y="57.5" text-anchor="middle" fill="{MUTED}" font-size="11" font-weight="500">Score (%)</text>'
    )

    # Horizontal dotted gridlines + Y ticks
    for mark in range(floor, ceil + 1, y_step):
        yy = y(mark / 100)
        out.append(
            f'<line x1="{left}" x2="{width - right}" y1="{yy:.1f}" y2="{yy:.1f}" '
            f'stroke="{GRID}" stroke-width="1" stroke-dasharray="1.5 3.5"/>'
        )
        out.append(
            f'<text x="{left - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{MUTED}" font-size="11.5">{mark}</text>'
        )

    # Vertical dotted gridlines + log X ticks
    tick = low
    while tick <= high * 1.001:
        xx = x(tick)
        label = f"${tick:.4f}".rstrip("0").rstrip(".")
        out.append(
            f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{top}" y2="{height - bottom}" '
            f'stroke="{GRID}" stroke-width="1" stroke-dasharray="1.5 3.5"/>'
        )
        out.append(
            f'<text x="{xx:.1f}" y="{height - bottom + 19}" text-anchor="middle" fill="{MUTED}" font-size="11.5">{label}</text>'
        )
        tick *= 10

    # Bottom-right Avg cost pill
    pill_w = 156
    out.append(
        f'<rect x="{width - right - pill_w}" y="{height - bottom + 28}" width="{pill_w}" height="20" rx="3" fill="{PILL_BG}"/>'
        f'<text x="{width - right - pill_w / 2:.1f}" y="{height - bottom + 41.5}" text-anchor="middle" '
        f'fill="{MUTED}" font-size="11" font-weight="500">Avg cost (USD) per attempt</text>'
    )

    # Pareto frontier curve
    edge = sorted((m for m in priced if m["frontier"]), key=lambda m: m["cost"])
    frontier_pts = [(x(m["cost"]), y(m["score"])) for m in edge]
    frontier_segments = list(itertools.pairwise(frontier_pts))
    if len(frontier_pts) >= 2:
        pts_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in frontier_pts)
        out.append(
            f'<polyline points="{pts_str}" fill="none" stroke="{INK}" stroke-opacity="0.52" '
            f'stroke-width="1.75" stroke-dasharray="5 4" stroke-linejoin="round" stroke-linecap="round"/>'
        )
    elif len(frontier_pts) == 1:
        px, py = frontier_pts[0]
        out.append(
            f'<polyline points="{px:.1f},{py:.1f} {width - right:.1f},{py:.1f}" fill="none" '
            f'stroke="{INK}" stroke-opacity="0.45" stroke-width="1.75" stroke-dasharray="5 4"/>'
        )

    # Prepare items & non-overlapping pill positions
    items = []
    seen_providers = []
    for model in sorted(priced, key=lambda m: m["cost"]):
        prov_label, color, shape = provider_style(model["model"])
        if (prov_label, color, shape) not in seen_providers:
            seen_providers.append((prov_label, color, shape))
        px, py = x(model["cost"]), y(model["score"])
        score_str = f"{model['score'] * 100:.1f}%"
        pill_text = f"{model['name']} {score_str}"
        pw = max(72.0, len(pill_text) * 6.35 + 16.0)
        ph = 21.0
        items.append(
            {
                "model": model,
                "provider": prov_label,
                "color": color,
                "shape": shape,
                "px": px,
                "py": py,
                "pw": pw,
                "ph": ph,
                "score_str": score_str,
            }
        )

    pill_rects = _place_pills(
        items,
        (left + 4, top + 4, width - right - 4, height - bottom - 4),
        frontier_segments,
    )

    # Render points + pills (dominated first, frontier on top)
    draw_order = sorted(
        range(len(items)), key=lambda i: (items[i]["model"]["frontier"], i)
    )
    for idx in draw_order:
        it = items[idx]
        m = it["model"]
        px, py, color, shape = it["px"], it["py"], it["color"], it["shape"]
        rx1, ry1, rx2, ry2 = pill_rects[idx]
        pw, ph = rx2 - rx1, ry2 - ry1
        nearest_x = max(rx1, min(px, rx2))
        nearest_y = max(ry1, min(py, ry2))
        dist = math.hypot(nearest_x - px, nearest_y - py)

        wins_text = (
            f"{int(m['wins'])}" if float(m["wins"]).is_integer() else f"{m['wins']:.1f}"
        )
        total_cost_str = (
            f"${m['total_cost']:.2f}" if m.get("total_cost") is not None else "n/a"
        )
        status_label = (
            "On Pareto frontier"
            if m["frontier"]
            else (
                f"Dominated by {m['dominated_by']}"
                if m.get("dominated_by")
                else "Below frontier"
            )
        )
        aria = (
            f"{m['name']}: {m['score'] * 100:.1f}%, {wins_text}/{m['attempts']} wins, "
            f"{money(m['cost'])} avg cost, {total_cost_str} total, "
            f"{round(m.get('output_tokens', 0)):,} avg output tokens, {status_label}"
        )
        attrs = (
            f'class="pareto-point" tabindex="0" role="button" '
            f'aria-label="{html.escape(aria)}" '
            f'data-name="{html.escape(m["name"])}" '
            f'data-provider="{html.escape(it["provider"])}" '
            f'data-color="{color}" '
            f'data-score="{m["score"] * 100:.1f}%" '
            f'data-wins="{wins_text}/{m["attempts"]}" '
            f'data-cost="{money(m["cost"])}" '
            f'data-total-cost="{total_cost_str}" '
            f'data-tokens="{round(m.get("output_tokens", 0)):,}" '
            f'data-frontier="{"true" if m["frontier"] else "false"}" '
            f'data-dominated-by="{html.escape(m.get("dominated_by") or "")}"'
        )
        group_opacity = "" if m["frontier"] else ' opacity="0.9"'
        out.append(f"<g {attrs}{group_opacity}>")
        if dist > 11.0:
            out.append(
                f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{nearest_x:.1f}" y2="{nearest_y:.1f}" '
                f'stroke="{color}" stroke-opacity="0.55" stroke-width="1.1"/>'
            )
        out.append(_marker_svg(shape, px, py, color, m["frontier"]))
        # Pill halo + pill fill + crisp dark label
        out.append(
            f'<rect x="{rx1:.1f}" y="{ry1:.1f}" width="{pw:.1f}" height="{ph:.1f}" '
            f'rx="3" fill="{color}" stroke="{PAPER}" stroke-width="1.5"/>'
        )
        out.append(
            f'<text x="{rx1 + pw / 2:.1f}" y="{ry1 + 14.3:.1f}" text-anchor="middle" '
            f'fill="#141413" font-size="11.5" font-weight="600">'
            f"{html.escape(m['name'])}"
            f'<tspan font-weight="500" fill-opacity="0.78"> {it["score_str"]}</tspan></text>'
        )
        out.append("</g>")

    # Bottom legend: provider markers + Pareto frontier line
    legend_y = height - 20
    lx = float(left)
    for prov_label, color, shape in seen_providers:
        out.append(_marker_svg(shape, lx + 5, legend_y - 3.5, color, False, r=4.3))
        out.append(
            f'<text x="{lx + 15:.1f}" y="{legend_y:.1f}" fill="{MUTED}" font-size="11.5">{html.escape(prov_label)}</text>'
        )
        lx += 22 + len(prov_label) * 6.8 + 14
    out.append(
        f'<line x1="{lx:.1f}" y1="{legend_y - 3.5:.1f}" x2="{lx + 20:.1f}" y2="{legend_y - 3.5:.1f}" '
        f'stroke="{INK}" stroke-opacity="0.55" stroke-width="1.75" stroke-dasharray="4 3"/>'
        f'<text x="{lx + 26:.1f}" y="{legend_y:.1f}" fill="{MUTED}" font-size="11.5">Pareto frontier</text>'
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


def best_line(pool, name):
    evaluated = [m for m in pool if name in m["environments"]]
    if not evaluated:
        return "Run via worlds.bench"
    top = max(evaluated, key=lambda m: m["environments"][name])
    rate = top["environments"][name]
    return (
        f"Best: {html.escape(top['name'])} · {rate:.0%}"
        if rate
        else "No model has won yet"
    )


def page(models, svg, suites=None, extra_models=None):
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
    score_pool = list(models) + list(extra_models or ())
    demo_worlds = {**EXTRA_WORLDS, **WORLDS}
    cards = ""
    for name, entry in demo_worlds.items():
        if name in CARDS_HIDDEN:
            continue
        title, folder, blurb, *rest = entry
        target = rest[0] if rest else folder
        pictures = (
            p for p in sorted((ROOT / folder).glob("preview.*")) if p.suffix != ".py"
        )
        preview_path = next(pictures, None)
        if preview_path is None:
            continue
        preview = preview_path.relative_to(ROOT)
        base = REPO.replace("/tree/", "/blob/") if (ROOT / target).is_file() else REPO
        cards += (
            f'<a class="card" href="{base}{target}"><img loading="lazy" src="{preview}" alt="{html.escape(title)} preview">'
            f"<h3>{html.escape(title)}</h3><p>{html.escape(blurb)}</p>"
            f'<p class="best">{best_line(score_pool, name)}</p></a>'
        )

    if not suites:
        core_n = len(WORLDS)
        suites = [
            (
                "core",
                f"Core {core_n}",
                f"{core_n} one-image worlds ({models[0]['attempts']} attempts per model).",
                svg,
            )
        ]

    tabs_html = ""
    if len(suites) > 1:
        buttons = []
        for i, (key, label, _, _) in enumerate(suites):
            active = " active" if i == 0 else ""
            buttons.append(
                f'<button type="button" class="tab{active}" data-suite="{html.escape(key)}">{html.escape(label)}</button>'
            )
        tabs_html = f'<div class="tabs" role="tablist">{"".join(buttons)}</div>'

    panels_html = []
    for i, (key, _, caption, panel_svg) in enumerate(suites):
        hidden = "" if i == 0 else " hidden"
        panels_html.append(
            f'<div class="chart-panel" data-suite="{html.escape(key)}"{hidden}>'
            f"{panel_svg}"
            f'<p class="chart-caption">{html.escape(caption)}</p>'
            f"</div>"
        )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Whimsical RL · model results and demos</title>
<link rel="icon" href="data:,">
<style>
:root{{--ink:{INK};--muted:{MUTED};--line:{LINE};--accent:{ACCENT};--paper:{PAPER};--pill:{PILL_BG}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 ui-sans-serif,system-ui,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:56px 24px 96px}}
h1{{font:600 44px/1.1 ui-serif,Georgia,serif;margin:0 0 12px;letter-spacing:-.01em}}
h2{{font:600 26px/1.2 ui-serif,Georgia,serif;margin:64px 0 8px}}
.lede{{font-size:19px;max-width:62ch;margin:0}}.note{{color:var(--muted);max-width:72ch;font-size:15px}}
a{{color:var(--accent)}}
.pareto-wrap{{position:relative;margin-top:20px}}
.tabs{{display:inline-flex;gap:4px;padding:4px;background:var(--pill);border-radius:6px;margin-bottom:12px}}
.tab{{appearance:none;border:0;background:transparent;color:var(--muted);font:500 13.5px/1 ui-sans-serif,system-ui,sans-serif;padding:7px 12px;border-radius:4px;cursor:pointer}}
.tab:hover{{color:var(--ink)}}
.tab.active{{background:var(--ink);color:#fff}}
.chart-panel svg{{width:100%;height:auto;display:block;border:1px solid var(--line);border-radius:8px;background:var(--paper)}}
.chart-panel .pareto-point{{cursor:pointer;transition:opacity .12s ease;outline:none}}
.chart-panel .pareto-point:focus-visible rect{{stroke:var(--ink);stroke-width:2}}
.chart-panel svg.dimming .pareto-point{{opacity:.28}}
.chart-panel svg.dimming .pareto-point.hovered{{opacity:1}}
.chart-caption{{color:var(--muted);font-size:13.5px;margin:10px 0 0}}
.chart-defs{{margin-top:12px;padding-top:12px;border-top:1px solid var(--line);font-size:13.5px;color:var(--muted);display:grid;gap:4px;max-width:72ch}}
.chart-defs b{{color:var(--ink);font-weight:600}}
.tooltip{{position:fixed;z-index:20;pointer-events:none;background:#1c1b19;color:#fbfaf7;padding:10px 12px;border-radius:6px;font-size:12.5px;line-height:1.45;box-shadow:0 8px 24px rgba(0,0,0,.18);min-width:190px;opacity:0;transition:opacity .1s ease}}
.tooltip.show{{opacity:1}}
.tooltip .tt-head{{display:flex;align-items:center;gap:7px;font-weight:600;font-size:13px;margin-bottom:4px}}
.tooltip .tt-dot{{width:8px;height:8px;border-radius:2px;flex:none}}
.tooltip .tt-row{{display:flex;justify-content:space-between;gap:16px;color:#d6d3cd}}
.tooltip .tt-row span:last-child{{color:#fbfaf7;font-variant-numeric:tabular-nums}}
.tooltip .tt-foot{{margin-top:5px;padding-top:5px;border-top:1px solid rgba(255,255,255,.14);font-size:11.5px;color:#d6d3cd}}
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
<p class="lede">{len(demo_worlds)} simulated worlds behind one Gymnasium interface. A model sees the board or camera feed, submits a plan, and the simulator grades it. {html.escape(best["name"])} leads the core suite at {best["score"]:.1%}.</p>

<h2>Score against cost</h2>
<div class="pareto-wrap">
{tabs_html}
{"".join(panels_html)}
<div class="chart-defs">
<div><b>Score</b> is the win rate averaged across environments, each counted equally.</div>
<div><b>Cost</b> is the mean USD spend per attempt at list API pricing. The dashed line connects the Pareto frontier: models where no other model is both cheaper and higher-scoring.</div>
</div>
</div>
<div class="tooltip" id="pareto-tooltip" role="status" aria-live="polite"></div>

<h2>Results by environment</h2>
<p class="note">Each model plays the same {models[0]["attempts"]} attempts: three seeds for each of 17 task variants, plus 12 Backwards exercises written forward and reversed. ★ marks the frontier. Hover a cell for its variants.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Score</th><th>Cost</th>{heads}</tr></thead><tbody>{body}</tbody></table></div>

<h2>Demos</h2>
<p class="note">Each preview is rendered by code from a graded episode. Open a card for the environment's rules and commands.</p>
<div class="grid">{cards}</div>

<h2>Run your own model</h2>
<pre>uv run --frozen --all-extras python -m worlds.bench.run anthropic:claude-fable-5-2
uv run --frozen --all-extras python -m worlds.bench.run antigravity:gemini-helium-medium
uv run --frozen --all-extras python -m worlds.bench.run "command:python my_harness.py"
uv run --frozen --all-extras python -m worlds.bench.site</pre>
<p class="note">Any model or harness that can read a prompt and an image and return JSON can play. See the <a href="{REPO.replace("/tree/main/", "")}#run-any-model-or-harness">README</a>.</p>
</main>
<script>
(() => {{
  const tabs = document.querySelectorAll('.tab');
  const panels = document.querySelectorAll('.chart-panel');
  tabs.forEach(tab => tab.addEventListener('click', () => {{
    const key = tab.dataset.suite;
    tabs.forEach(t => t.classList.toggle('active', t === tab));
    panels.forEach(p => {{ p.hidden = p.dataset.suite !== key; }});
  }}));
  const tip = document.getElementById('pareto-tooltip');
  function showPoint(svg, pt, cx, cy) {{
    svg.classList.add('dimming');
    pt.classList.add('hovered');
    const d = pt.dataset;
    const status = d.frontier === 'true'
      ? 'On Pareto frontier'
      : (d.dominatedBy ? `Dominated by ${{d.dominatedBy}}` : 'Below frontier');
    tip.innerHTML =
      `<div class="tt-head"><span class="tt-dot" style="background:${{d.color}}"></span>${{d.name}}</div>` +
      `<div class="tt-row"><span>Score</span><span>${{d.score}}</span></div>` +
      `<div class="tt-row"><span>Wins</span><span>${{d.wins}}</span></div>` +
      `<div class="tt-row"><span>Avg cost</span><span>${{d.cost}}</span></div>` +
      `<div class="tt-row"><span>Total cost</span><span>${{d.totalCost}}</span></div>` +
      `<div class="tt-row"><span>Avg output</span><span>${{d.tokens}} tok</span></div>` +
      `<div class="tt-foot">${{status}}</div>`;
    tip.classList.add('show');
    place(cx, cy);
  }}
  function hidePoint(svg, pt) {{
    svg.classList.remove('dimming');
    pt.classList.remove('hovered');
    tip.classList.remove('show');
  }}
  document.querySelectorAll('.chart-panel svg').forEach(svg => {{
    const points = svg.querySelectorAll('.pareto-point');
    points.forEach(pt => {{
      pt.addEventListener('mouseenter', e => showPoint(svg, pt, e.clientX, e.clientY));
      pt.addEventListener('mousemove', e => place(e.clientX, e.clientY));
      pt.addEventListener('mouseleave', () => hidePoint(svg, pt));
      pt.addEventListener('focus', () => {{
        const rect = pt.getBoundingClientRect();
        showPoint(svg, pt, rect.right, rect.top);
      }});
      pt.addEventListener('blur', () => hidePoint(svg, pt));
      pt.addEventListener('keydown', e => {{
        if (e.key === 'Escape') {{
          hidePoint(svg, pt);
        }}
      }});
    }});
  }});
  function place(cx, cy) {{
    const pad = 14;
    const x = Math.min(window.innerWidth - tip.offsetWidth - pad, cx + pad);
    const y = Math.min(window.innerHeight - tip.offsetHeight - pad, cy + pad);
    tip.style.left = Math.max(pad, x) + 'px';
    tip.style.top = Math.max(pad, y) + 'px';
  }}
}})();
</script>
</body></html>
"""


EXTRA_NAMES = {
    "alarm": "Last Alarm",
    "concert3d": "Concert",
    "cottagebowl": "Cottage Bowl",
    "cottagebowl3d": "Cottage Bowl 3D",
    "cups_real": "Cups (Real Video)",
    "dockyard3d": "Dockyard",
    "eyeread": "EyeRead",
    "grocery3d": "Grocery",
    "hotelroom": "Hotel Room",
    "cottagebowl_real": "Cottage Bowl (Real Video)",
    "keysound": "Keysound",
    "keysound_real": "Keysound (Real Audio)",
    "lipread_real": "LipRead (Real Video)",
    "maze": "Maze",
    "pandemic": "Pandemic",
    "poker": "Poker",
    "proofgame": "Proof Game",
    "retro_real": "Chess Retro (Real Video)",
    "spacewalk3d": "Spacewalk",
    "sudoku": "Variant Sudoku",
    "voicelie_real": "VoiceLie (Real Audio)",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "evals/bench")
    args = parser.parse_args()
    is_default = args.results.resolve() == (ROOT / "evals/bench").resolve()
    models = summarize(
        args.results, exclude=SITE_EXCLUDED if is_default else frozenset()
    )
    svg = chart(models, title="Whimsical RL")
    core_n = len(models[0]["environments"]) if models else len(WORLDS)
    core_attempts = models[0]["attempts"] if models else 0
    suites = [
        (
            "core",
            f"Core {core_n}",
            f"{core_n} one-image worlds ({core_attempts} attempts per model). Hover any priced model for details; subscription-only models appear in the table below.",
            svg,
        )
    ]
    extra_dir = ROOT / "evals/extra"
    extra_models = []
    if is_default and list(extra_dir.glob("*.jsonl")):
        extra_models = summarize(
            extra_dir, require_all_envs=True, exclude=SITE_EXCLUDED
        )
        all_models = summarize(
            [args.results, extra_dir], require_all_envs=True, exclude=SITE_EXCLUDED
        )
        if extra_models:
            extra_envs = sorted(extra_models[0]["environments"])
            extra_n = len(extra_envs)
            extra_attempts = extra_models[0]["attempts"]
            extra_names = ", ".join(
                EXTRA_NAMES.get(env, env.title()) for env in extra_envs
            )
            extra_svg = chart(extra_models, title=f"Whimsical RL · Extra {extra_n}")
            full_extra = summarize(
                extra_dir, require_all_envs=True, exclude=frozenset({"concert"})
            )
            if full_extra:
                full_n = len(full_extra[0]["environments"])
                full_svg = chart(full_extra, title=f"Whimsical RL · Extra {full_n}")
                (extra_dir / "pareto.svg").write_text(full_svg + "\n")
            suites.append(
                (
                    "extra",
                    f"Extra {extra_n}",
                    f"{extra_n} multi-turn or non-single-image worlds: {extra_names} ({extra_attempts} attempts per model).",
                    extra_svg,
                )
            )
        if all_models:
            all_n = len(all_models[0]["environments"])
            all_attempts = all_models[0]["attempts"]
            all_svg = chart(all_models, title=f"Whimsical RL · All {all_n}")
            suites.append(
                (
                    "all",
                    f"All {all_n}",
                    f"All {all_n} environments combined ({all_attempts} attempts per model), macro-averaged equally across worlds.",
                    all_svg,
                )
            )
    (args.results / "results.json").write_text(json.dumps(models, indent=1) + "\n")
    (args.results / "pareto.svg").write_text(svg + "\n")
    (args.results / "results.md").write_text(table(models) + "\n")
    (ROOT / "index.html").write_text(
        page(models, svg, suites=suites, extra_models=extra_models)
    )
    readme = ROOT / "README.md"
    before, _, rest = readme.read_text().partition("<!-- results -->")
    readme.write_text(
        f"{before}<!-- results -->\n{table(models)}\n<!-- /results -->{rest.partition('<!-- /results -->')[2]}"
    )
    print(table(models))


if __name__ == "__main__":
    main()
