"""Run a submitted program on inputs in a separate, resource-limited Python process."""

import json
import resource
import subprocess
import sys
import tempfile

HARNESS = """
import json, os, resource, sys, threading, time
report, sys.stdout = sys.stdout, open(os.devnull, "w")
def _used():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return peak
    # On Linux that peak starts at the size of the process that launched this one; VmHWM does not.
    try:
        with open("/proc/self/status") as f:
            return next(int(l.split()[1]) for l in f if l.startswith("VmHWM:")) * 1024
    except (OSError, StopIteration):
        return peak * 1024
def _watch_rss():
    while True:
        if _used() > (512 << 20):
            os._exit(137)
        time.sleep(0.01)
threading.Thread(target=_watch_rss, daemon=True).start()
def kind(value):
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, [kind(v) for v in value]]
    return type(value).__name__
def finish(result):
    if _used() > (512 << 20):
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
    """The 512 MB cap is on memory in use, the same on every platform.

    Linux also caps reserved address space, well above it: a cap of 512 MB there refused a
    program that only reserved a large thread stack, which macOS graded as a pass.
    """
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
    if sys.platform != "darwin":
        resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))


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
