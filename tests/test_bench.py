import inspect
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from worlds.backwards.references import number_words
from worlds.bench.run import attempt, jobs
from worlds.bench.site import chart, summarize


class BenchTest(unittest.TestCase):
    def test_a_command_harness_plays_and_is_graded_by_the_simulator(self):
        job = next(j for j in jobs() if j[0] == "marble")
        with tempfile.TemporaryDirectory() as cache:
            row = attempt("command:python examples/harness.py", job, cache)
            again = attempt("command:python examples/harness.py", job, cache)
        self.assertEqual(row["score"], 0.0)
        self.assertNotIn("error", row)
        self.assertIsNone(row["cost"])
        self.assertEqual(row, again)

    def test_an_attempt_saves_exactly_what_each_request_sent(self):
        job = next(j for j in jobs() if j[0] == "marble")
        with tempfile.TemporaryDirectory() as cache:
            row = attempt("command:python examples/harness.py", job, cache)
            self.assertEqual(row["requests"], [row["request_hash"]])
            folder = Path(cache) / "inputs"
            sent = json.loads((folder / f"{row['requests'][0]}.json").read_text())
            kept = sorted(p.name for p in (folder / "pictures").iterdir())
            attempt("command:python examples/harness.py", job, cache)
            self.assertEqual(kept, sorted(sent["pictures"]))
            self.assertEqual(
                kept, sorted(p.name for p in (folder / "pictures").iterdir())
            )
        self.assertIn("marble", sent["prompt"].lower())
        self.assertIn("properties", json.dumps(sent["schema"]))

    def test_backwards_accepts_a_reversed_program_from_any_harness(self):
        job = ("backwards", {"task": "number-words", "mode": "reversed"}, 1)
        source = inspect.getsource(number_words) + "solve = number_words\n"
        with tempfile.TemporaryDirectory() as cache:
            script = Path(cache) / "h.py"
            script.write_text(
                f"import json\nprint(json.dumps({{'program': {source[::-1]!r}}}))\n"
            )
            row = attempt(f"command:python {script}", job, cache)
        self.assertEqual(row["score"], 1.0)

    def test_a_failed_provider_call_is_a_recorded_loss(self):
        job = next(j for j in jobs() if j[0] == "marble")
        with tempfile.TemporaryDirectory() as cache:
            row = attempt("command:/nonexistent-harness", job, cache)
        self.assertEqual(row["score"], 0.0)
        self.assertTrue(row["error"])

    def test_a_harness_that_exits_with_an_error_is_a_failed_call(self):
        job = next(j for j in jobs() if j[0] == "marble")
        with tempfile.TemporaryDirectory() as cache:
            script = Path(cache) / "h.py"
            script.write_text("import sys\nsys.exit('out of usage')\n")
            row = attempt(f"command:python {script}", job, cache)
        self.assertEqual(row["score"], 0.0)
        self.assertTrue(row["error"])

    def test_frontier_keeps_only_models_no_other_beats_on_both_axes(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, score, cost in (
                ("cheap", 0, 0.001),
                ("waste", 0, 0.01),
                ("best", 1, 0.1),
                ("unpriced", 0, None),
            ):
                row = {
                    "model": f"chat:{name}",
                    "environment": "marble",
                    "variant": "default",
                }
                row |= {"score": score, "cost": cost}
                (Path(folder) / f"{name}.jsonl").write_text(json.dumps(row) + "\n")
            models = summarize(Path(folder))
        self.assertEqual(
            {m["model"]: m["frontier"] for m in models},
            {
                "chat:best": True,
                "chat:cheap": True,
                "chat:waste": False,
                "chat:unpriced": False,
            },
        )
        self.assertEqual(
            {m["model"]: m["dominated_by"] for m in models},
            {
                "chat:best": None,
                "chat:cheap": None,
                "chat:waste": "cheap",
                "chat:unpriced": None,
            },
        )
        svg = chart(models)
        self.assertIn("<polyline", svg)
        self.assertIn("Pareto frontier", svg)
        self.assertIn('data-frontier="true"', svg)
        self.assertIn('tabindex="0"', svg)

    def test_chart_places_close_model_pills_without_overlap(self):
        import re

        models = [
            {
                "model": f"anthropic:claude-opus-{i}-0",
                "name": f"Claude Opus {i}.0",
                "score": 0.80 + i * 0.002,
                "wins": 64,
                "attempts": 78,
                "cost": 0.036 + i * 0.002,
                "total_cost": 2.8,
                "output_tokens": 1500,
                "frontier": i == 2,
                "dominated_by": None if i == 2 else "Claude Opus 2.0",
            }
            for i in range(3)
        ]
        svg = chart(models)
        rects = [
            (float(x), float(y), float(x) + float(w), float(y) + float(h))
            for x, y, w, h in re.findall(
                r'<rect x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)" rx="3" fill="#EC6442"',
                svg,
            )
        ]
        self.assertEqual(len(rects), 3)
        for i, a in enumerate(rects):
            for b in rects[i + 1 :]:
                overlaps = not (
                    a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
                )
                self.assertFalse(overlaps, f"Pills overlapped: {a} vs {b}")

    def test_summarize_require_all_envs_excludes_partial_runs(self):
        with tempfile.TemporaryDirectory() as root:
            core = Path(root) / "core"
            extra = Path(root) / "extra"
            core.mkdir()
            extra.mkdir()
            (core / "full.jsonl").write_text(
                json.dumps(
                    {
                        "model": "openai:gpt-6-astra",
                        "environment": "marble",
                        "variant": "default",
                        "score": 1.0,
                        "cost": 0.05,
                    }
                )
                + "\n"
            )
            (extra / "full.jsonl").write_text(
                json.dumps(
                    {
                        "model": "openai:gpt-6-astra",
                        "environment": "maze",
                        "variant": "10x15",
                        "score": 0.5,
                        "cost": 0.15,
                    }
                )
                + "\n"
            )
            (core / "partial.jsonl").write_text(
                json.dumps(
                    {
                        "model": "anthropic:claude-haiku-5-5",
                        "environment": "marble",
                        "variant": "default",
                        "score": 1.0,
                        "cost": 0.001,
                    }
                )
                + "\n"
            )
            combined = summarize([core, extra], require_all_envs=True)
        self.assertEqual([m["model"] for m in combined], ["openai:gpt-6-astra"])

    def test_a_harness_run_is_kept_apart_from_the_api_run_of_the_same_model(self):
        from worlds.bench.site import model_slug, short

        line = "command:python -m worlds.bench.claude_code claude-opus-5-5"
        self.assertEqual(short(line), "Claude Opus 5.5 via claude_code")
        self.assertEqual(short("anthropic:claude-opus-5-5"), "Claude Opus 5.5")
        self.assertEqual(
            short("claude-code:claude-opus-5-5"), "Claude Opus 5.5 via claude-code"
        )
        self.assertEqual(short("codex:gpt-6.3-astra"), "GPT-6.3 Astra via codex")
        self.assertEqual(
            short("openrouter:google/gemini-2.5-pro"), "google/gemini-2.5-pro"
        )
        self.assertEqual(short("command:/x/other.py claude-opus-5-5")[-9:], "via other")
        self.assertEqual(short("command:python h.py"), "python h.py")
        self.assertEqual(short("command: claude-opus-5-5"), "Claude Opus 5.5")
        self.assertEqual(model_slug(line), "command-claude_code-claude-opus-5-5")
        self.assertEqual(
            model_slug("claude-code:claude-opus-5-5"), "claude-code-claude-opus-5-5"
        )
        self.assertEqual(
            model_slug("openrouter:google/gemini-2.5-pro"),
            "openrouter-google-gemini-2.5-pro",
        )

    def test_unified_cli_runs_core_and_extra_envs_together_with_limit(self):
        import io
        import sys
        from contextlib import redirect_stdout

        from worlds.bench.__main__ import collect_jobs, main

        jobs_mixed = collect_jobs(envs=["marble", "maze"], limit=1)
        self.assertEqual(
            [(k, name) for k, name, _, _ in jobs_mixed],
            [("core", "marble"), ("extra", "maze")],
        )

        with self.assertRaises(SystemExit):
            collect_jobs(envs=["not-a-real-env"])

        with tempfile.TemporaryDirectory() as out_dir:
            harness = Path("examples/harness.py").resolve()
            model = f"command:{sys.executable} {harness}"
            buf = io.StringIO()
            with redirect_stdout(buf):
                main(
                    [
                        model,
                        "--env",
                        "marble,maze",
                        "--limit",
                        "1",
                        "--output",
                        out_dir,
                        "--parallel",
                        "1",
                    ]
                )
            out = Path(out_dir)
            jsonl_files = list(out.glob("*.jsonl"))
            self.assertEqual(len(jsonl_files), 1)
            rows = [
                json.loads(line) for line in jsonl_files[0].read_text().splitlines()
            ]
            self.assertEqual({row["environment"] for row in rows}, {"marble", "maze"})
            self.assertTrue((out / "results.md").exists())

            # A partial rerun on one env/seed preserves the other saved attempts
            with redirect_stdout(io.StringIO()):
                main(
                    [
                        model,
                        "--env",
                        "marble",
                        "--limit",
                        "1",
                        "--output",
                        out_dir,
                        "--parallel",
                        "1",
                    ]
                )
            rows_after = [
                json.loads(line) for line in jsonl_files[0].read_text().splitlines()
            ]
            self.assertEqual(
                {row["environment"] for row in rows_after}, {"marble", "maze"}
            )
            self.assertEqual(len(rows_after), 2)

            # Smoke, list and check flags work offline with no API keys
            for flag in ("--list", "--check", "--smoke"):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    main([flag])
                self.assertTrue(buf.getvalue().strip())

    def test_table_separates_same_model_name_across_different_providers(self):
        from worlds.bench.extra import table

        with tempfile.TemporaryDirectory() as folder:
            for slug, model_id, score in (
                ("gemini", "gemini:gemini-2.5-pro", 1.0),
                ("chat", "chat:gemini-2.5-pro", 0.0),
            ):
                row = {
                    "model": model_id,
                    "environment": "marble",
                    "variant": "default",
                    "seed": 0,
                    "score": score,
                    "cost": 0.0,
                }
                (Path(folder) / f"{slug}.jsonl").write_text(json.dumps(row) + "\n")
            md = table(folder)
        self.assertIn("gemini:gemini-2.5-pro", md)
        self.assertIn("chat:gemini-2.5-pro", md)
        self.assertIn("100% of 1", md)
        self.assertIn("0% of 1", md)


if __name__ == "__main__":
    unittest.main()


class CodexHarness(unittest.TestCase):
    def test_every_tool_is_off_and_codex_must_say_so(self):
        from worlds.bench import codex

        words = codex.line("gpt-6.3-astra", ["a.png"], "schema.json", "out.json")
        off = {words[i + 1] for i, word in enumerate(words) if word == "--disable"}
        self.assertLessEqual(
            {"shell_tool", "unified_exec", "code_mode_host", "browser_use"}, off
        )
        self.assertIn('web_search="disabled"', words)
        self.assertNotIn("--enable", words)
        closed = {
            "type": "item.completed",
            "item": {"type": "error", "message": f"x {codex.CLOSED} y"},
        }
        self.assertTrue(codex.toolless([closed]))
        self.assertFalse(codex.toolless([{"type": "turn.started"}]))
        form = codex.strict(
            {"type": "object", "properties": {"a": {"uniqueItems": True}}}
        )
        self.assertEqual(form["required"], ["a"])
        self.assertFalse(form["additionalProperties"])


def test_cameraman_looks_through_the_viewfinder_before_recording(monkeypatch, tmp_path):
    from worlds.bench import run
    from worlds.cameraman.moving import KEYS, moments
    from worlds.cameraman.scene import CUTS
    from worlds.cameraman.tracked import real_camera

    asked = []
    names = ("pan", "tilt", "zoom")

    def right(model, prompt, image, schema, cache):
        asked.append((prompt, len(image)))
        cut = int(prompt.split("This is cut ")[1][0]) - 1
        path = real_camera(cut, mirrored=True)[moments(cut) - CUTS[cut]]
        plan = {
            "settings": [dict(zip(names, row)) for row in path.tolist()],
            "record": "first look" not in prompt,
        }
        usage = {"input_tokens": 1, "output_tokens": 1, "cost": 0.5, "seconds": 1.0}
        return {"request_hash": "h", "proposal": plan} | usage

    monkeypatch.setattr(run, "ask", right)
    job = ("cameraman", {"case": "reverse-marks"}, 3)
    row = run.attempt("x:y", job, tmp_path)
    assert 0.85 < row["score"] < 1 and "like the real video" in row["reason"]
    assert row["looks"] == [2] * 6 and row["cost"] == 6.0
    assert np.shape(row["actions"]) == (6, KEYS, 3)
    assert "This is your last look" not in asked[1][0]
    assert [n for _, n in asked[:3]] == [1, 2, 1]
    assert "Earlier cuts were recorded at" in asked[2][0]

    still = [{"pan": 2.0, "tilt": 0.0, "zoom": 1.0}] * KEYS

    def never(model, prompt, image, schema, cache):
        return right(model, prompt, image, schema, cache) | {
            "proposal": {"settings": still, "record": False}
        }

    monkeypatch.setattr(run, "ask", never)
    row = run.attempt("x:y", job, tmp_path)  # the last look is recorded regardless
    assert row["score"] < 0.1 and row["looks"] == [run.LOOKS] * 6

    def wild(model, prompt, image, schema, cache):
        return right(model, prompt, image, schema, cache) | {
            "proposal": {"settings": [still[0] | {"pan": 99}] * KEYS, "record": True}
        }

    monkeypatch.setattr(run, "ask", wild)
    row = run.attempt("x:y", job, tmp_path)
    assert (row["reason"], row["actions"]) == ("sent no camera", [])
