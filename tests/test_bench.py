import json
import tempfile
import unittest
from pathlib import Path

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

    def test_backwards_accepts_a_reversed_program_from_any_harness(self):
        job = ("backwards", {"task": "even-sum", "mode": "reversed"}, 1)
        source = "def solve(values):\n    return sum(v for v in values if v % 2 == 0)\n"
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

    def test_frontier_keeps_only_models_no_other_beats_on_both_axes(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, score, cost in (
                ("cheap", 0, 0.001),
                ("waste", 0, 0.01),
                ("best", 1, 0.1),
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
            {"chat:best": True, "chat:cheap": True, "chat:waste": False},
        )
        self.assertIn("<polyline", chart(models))


if __name__ == "__main__":
    unittest.main()
