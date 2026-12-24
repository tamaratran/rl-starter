"""Grade the camera paths saved from `Whim/Cameraman-v1` runs against the measured camera.

    python -m worlds.cameraman.regrade

Rewrites each `evals/cameraman-v1/**/*.jsonl` row into `evals/cameraman-v2/` with the score
`Whim/Cameraman-v2` gives its recorded settings. No model is run: each model chose these
settings while looking at the v1 picture, which `regraded_from` records.
"""

import json
from pathlib import Path

from .scene import SHOTS
from .tracked import replay

ROOT = Path(__file__).resolve().parents[2]
OLD, NEW = ROOT / "evals/cameraman-v1", ROOT / "evals/cameraman-v2"


def main():
    for path in sorted(OLD.glob("*/*.jsonl")):
        rows = []
        for row in map(json.loads, path.read_text().splitlines()):
            if row.get("environment") != "cameraman":
                continue
            was = {"world": row.get("world"), "score": row["score"]}
            if len(row.get("actions") or []) == SHOTS:
                trace = {"seed": row["seed"], "actions": row["actions"]}
                verdict = replay(trace | {"case": row["options"]["case"]})[1]
                row |= {"score": verdict["score"], "reason": verdict["reason"]}
            row |= {"world": "Whim/Cameraman-v2", "regraded_from": was}
            rows.append(row)
        out = NEW / path.relative_to(OLD)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(row) + "\n" for row in rows))
        scores = [round(row["score"], 2) for row in rows]
        print(out.relative_to(ROOT), [round(row["regraded_from"]["score"], 2) for row in rows], "->", scores)  # fmt: skip


if __name__ == "__main__":
    main()
