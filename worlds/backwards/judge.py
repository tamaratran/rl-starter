"""Run a submitted program on inputs in a separate, resource-limited Python process."""

import json
import resource
import subprocess
import sys
import tempfile

HARNESS = """
import json, sys
job = json.load(sys.stdin)
try:
    scope = {}
    exec(compile(job["source"], "submission.py", "exec"), scope)
    solve = scope["solve"]
except SyntaxError:
    print(json.dumps({"stage": "syntax"})); raise SystemExit
except BaseException:
    print(json.dumps({"stage": "load"})); raise SystemExit
answers = []
for args in job["inputs"]:
    try:
        answers.append({"value": solve(*args)})
    except BaseException as exc:
        answers.append({"error": type(exc).__name__})
try:
    print(json.dumps({"stage": "ran", "answers": answers}))
except (TypeError, ValueError):
    print(json.dumps({"stage": "ran", "answers": [{"error": "unprintable"}] * len(answers)}))
"""


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))


def run(source, inputs):
    """Return the stage reached and one answer per input. Expected values never enter the child."""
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
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"stage": "crash"}
