"""Run any model or harness on any environment in one command.

Examples:
    python -m worlds.bench --list
    python -m worlds.bench --smoke
    python -m worlds.bench anthropic:claude-sonnet-5-5 --env marble --env pixeldiff --limit 1
    python -m worlds.bench claude-code:claude-sonnet-5-5 codex:gpt-6.3-astra --env cups --limit 2
    python -m worlds.bench openrouter:google/gemini-2.5-pro --suite core --limit 1
    python -m worlds.bench "command:python examples/harness.py" --env marble --limit 1
"""

import argparse
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from . import extra, run
from .models import provider_status
from .site import model_slug


def parse_envs(values):
    """Expand repeated and comma-separated --env arguments."""
    names = []
    for value in values or ():
        for part in value.split(","):
            part = part.strip()
            if part:
                names.append(part)
    return names


def catalog(take=None):
    """Return ordered (core_jobs, extra_jobs) lists."""
    return list(run.jobs()), list(extra.jobs(take))


def collect_jobs(suite="core", envs=None, take=None, seeds=None, limit=None):
    """Select jobs across core and extra suites with optional env, seed and per-env limits."""
    core_jobs, extra_jobs = catalog(take)
    core_names = {job[0] for job in core_jobs}
    extra_names = {job[0] for job in extra_jobs}
    known = core_names | extra_names

    selected = set(envs or ())
    if selected:
        unknown = sorted(selected - known)
        if unknown:
            valid = ", ".join(sorted(known))
            raise SystemExit(
                f"Unknown environment(s): {', '.join(unknown)}. Valid: {valid}"
            )
        tagged = [
            ("core", job[0], job[2], job) for job in core_jobs if job[0] in selected
        ]
        tagged += [
            ("extra", job[0], job[2], job) for job in extra_jobs if job[0] in selected
        ]
    else:
        tagged = []
        if suite in ("core", "all"):
            tagged += [("core", job[0], job[2], job) for job in core_jobs]
        if suite in ("extra", "all"):
            tagged += [("extra", job[0], job[2], job) for job in extra_jobs]

    if seeds:
        wanted = set(seeds)
        tagged = [item for item in tagged if item[2] in wanted]

    if limit is not None:
        counts = defaultdict(int)
        capped = []
        for item in tagged:
            if counts[item[1]] < limit:
                counts[item[1]] += 1
                capped.append(item)
        tagged = capped

    return tagged


def run_job(model, cache, item):
    kind, _, _, job = item
    if kind == "core":
        return [run.attempt(model, job, cache)]
    return extra.attempt(model, cache, job)


def format_providers():
    lines = ["Providers & harnesses:"]
    for item in provider_status():
        mark = "ready" if item["ready"] else "not set"
        lines.append(
            f"  {item['provider']:<12} [{mark:<7}]  {item['example']:<36}  ({item['detail']})"
        )
    return "\n".join(lines)


def format_listing(take=None):
    core_jobs, extra_jobs = catalog(take)
    core_counts = Counter(job[0] for job in core_jobs)
    extra_counts = Counter(job[0] for job in extra_jobs)
    lines = [
        f"Core environments ({len(core_counts)}, {len(core_jobs)} attempts):",
        "  "
        + ", ".join(f"{name} ({core_counts[name]})" for name in sorted(core_counts)),
        "",
        f"Extra environments ({len(extra_counts)}, {len(extra_jobs)} attempts):",
        "  "
        + ", ".join(f"{name} ({extra_counts[name]})" for name in sorted(extra_counts)),
        "",
        format_providers(),
    ]
    return "\n".join(lines)


def smoke():
    """Verify the harness contract locally on one Marble attempt with no API keys."""
    harness_path = Path(__file__).resolve().parents[2] / "examples" / "harness.py"
    model = f"command:{sys.executable} {harness_path}"
    job = next(job for job in run.jobs() if job[0] == "marble")
    with tempfile.TemporaryDirectory() as cache:
        row = run.attempt(model, job, cache)
    if row.get("error"):
        raise SystemExit(f"Smoke test failed: {row['reason']}")
    print(
        f"Smoke test passed: {model} on marble -> score={row['score']}, reason={row['reason']!r}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m worlds.bench",
        description="Run any model or harness on any environment in rl-starter.",
    )
    parser.add_argument(
        "models",
        nargs="*",
        help="provider:name specs (e.g. anthropic:claude-sonnet-5-5, claude-code:claude-sonnet-5-5, codex:gpt-6.3-astra, openrouter:google/gemini-2.5-pro, command:...)",
    )
    parser.add_argument(
        "--suite",
        choices=("core", "extra", "all"),
        default="core",
        help="environment suite when --env is not given (default: core)",
    )
    parser.add_argument(
        "--env",
        action="append",
        help="run specific environment(s) from either suite; repeatable or comma-separated",
    )
    parser.add_argument(
        "--seed",
        type=int,
        action="append",
        help="limit to specific seed(s)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="run at most N attempts per environment (useful for quick smoke runs)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evals/runs"),
        help="directory for JSONL logs, reply cache and results.md (default: evals/runs)",
    )
    parser.add_argument(
        "--take",
        type=Path,
        help="Keysound take directory; Keysound is skipped without one",
    )
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="ignore cached replies and call the model/harness live",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="list all environments and configured providers/harnesses",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="check which providers and CLI harnesses are configured on this machine",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run a fast offline check using examples/harness.py on one Marble attempt",
    )
    args = parser.parse_args(argv)

    if args.list:
        print(format_listing(args.take))
        return
    if args.check:
        print(format_providers())
        return
    if args.smoke:
        smoke()
        return

    if args.no_cache:
        os.environ["BENCH_NO_CACHE"] = "1"

    envs = parse_envs(args.env)
    if not args.models:
        if args.output.exists() and list(args.output.glob("*.jsonl")):
            (args.output / "results.md").write_text(extra.table(args.output))
            print(f"Updated {args.output / 'results.md'}")
            return
        parser.print_help()
        return

    todo = collect_jobs(
        suite=args.suite,
        envs=envs,
        take=args.take,
        seeds=args.seed,
        limit=args.limit,
    )
    if not todo:
        raise SystemExit("No benchmark jobs matched the given filters.")

    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "replies"
    for model in args.models:
        with ThreadPoolExecutor(args.parallel) as pool:
            rows = [
                row
                for batch in pool.map(partial(run_job, model, cache), todo)
                for row in batch
            ]
        path = args.output / f"{model_slug(model)}.jsonl"
        kept = []
        if path.exists():
            replaced = {(r["environment"], r["variant"], r["seed"]) for r in rows}
            old = map(json.loads, path.read_text().splitlines())
            kept = [
                row
                for row in old
                if (row["environment"], row["variant"], row["seed"]) not in replaced
            ]
        path.write_text("".join(json.dumps(r) + "\n" for r in kept + rows))
        wins = sum(r["score"] for r in rows)
        spent = sum(r.get("cost") or 0 for r in rows)
        failed = sum("error" in r for r in rows)
        print(
            f"{model}: {wins:.1f}/{len(rows)} wins, ${spent:.2f}, {failed} failed calls"
        )
    (args.output / "results.md").write_text(extra.table(args.output))


if __name__ == "__main__":
    main()
