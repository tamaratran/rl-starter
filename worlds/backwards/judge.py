"""Run a submitted program on inputs in a separate, resource-limited Python process."""

import json
import resource
import subprocess
import sys
import tempfile

HARNESS = """
import json, os, resource, sys, threading, time
report, sys.stdout = sys.stdout, open(os.devnull, "w")
if sys.platform == "darwin":
    def _watch_rss():
        while True:
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > (512 << 20):
                os._exit(137)
            time.sleep(0.01)
    threading.Thread(target=_watch_rss, daemon=True).start()
def kind(value):
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, [kind(v) for v in value]]
    return type(value).__name__
def finish(result):
    if sys.platform == "darwin" and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > (512 << 20):
        os._exit(137)
    report.write(json.dumps(result))
    report.flush()
    os._exit(0)
job = json.load(sys.stdin)
try:
    scope = {}
    exec(compile(job["source"], "submission.py", "exec"), scope)
    solve = scope["solve"]
except SyntaxError:
    finish({"stage": "syntax"})
except BaseException:
    finish({"stage": "load"})
answers = []
for args in job["inputs"]:
    try:
        value = solve(*args)
        json.dumps(value)
        answers.append({"value": value, "kind": kind(value)})
    except BaseException as exc:
        answers.append({"error": type(exc).__name__})
finish({"stage": "ran", "answers": answers})
"""


def kind(value):
    """The nested container and scalar types, which JSON alone would blur."""
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, [kind(v) for v in value]]
    return type(value).__name__


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
    if sys.platform != "darwin":
        resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))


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
        return json.loads(done.stdout)
    except json.JSONDecodeError:
        return {"stage": "crash"}
