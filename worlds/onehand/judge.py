"""Run a submitted program once per input in a separate, resource-limited process."""

import json
import subprocess
import sys
import tempfile

from worlds.backwards.judge import limits

HARNESS = """
import json, os, sys
report, sys.stdout = sys.stdout, open(os.devnull, "w")
def finish(result):
    report.write(json.dumps(result))
    report.flush()
    os._exit(0)
job = json.load(sys.stdin)
try:
    code = compile(job["source"], "submission.py", "exec")
except BaseException:
    finish({"stage": "syntax"})
answers = []
for given in job["inputs"]:
    try:
        scope = json.loads(json.dumps(given))
        exec(code, scope)
        value = scope["y"]
        if isinstance(value, tuple):
            raise TypeError("a tuple is not a list")
        json.dumps(value)
        answers.append({"value": value})
    except BaseException as exc:
        answers.append({"error": type(exc).__name__})
finish({"stage": "ran", "answers": answers})
"""


def run(source, inputs):
    """The stage reached and one answer per input. Expected values never enter the child."""
    job = json.dumps({"source": source, "inputs": inputs})
    with tempfile.TemporaryDirectory() as folder:
        try:
            done = subprocess.run(
                [sys.executable, "-I", "-S", "-c", HARNESS],
                input=job,
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
                cwd=folder,
                env={},
                preexec_fn=limits,
            )
        except subprocess.TimeoutExpired:
            return {"stage": "timeout"}
    try:
        return json.loads(done.stdout)
    except json.JSONDecodeError:
        return {"stage": "crash"}
