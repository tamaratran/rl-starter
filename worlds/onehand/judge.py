"""Run a submitted program once per input in a separate, resource-limited process."""

import json
import subprocess
import sys
import tempfile

from worlds.backwards.judge import limits

HARNESS = """
import builtins, json, os, sys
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
allowed = [None]  # how many more times code may be run or compiled; None outside a submission
def guard(event, args):
    if event in ("exec", "compile") and allowed[0] is not None:
        if not allowed[0]:
            raise RuntimeError("a submission may not run or compile code")
        allowed[0] -= 1
sys.addaudithook(guard)
for given in job["inputs"]:
    try:
        scope = json.loads(json.dumps(given))
        if job["names"] is not None:
            scope["__builtins__"] = {name: getattr(builtins, name) for name in job["names"]}
        allowed[0] = 1  # the submission itself
        try:
            exec(code, scope)
        finally:
            allowed[0] = None
        value = scope[job["out"]]
        if isinstance(value, tuple):
            raise TypeError("a tuple is not a list")
        json.dumps(value)
        answers.append({"value": value})
    except BaseException as exc:
        answers.append({"error": type(exc).__name__})
finish({"stage": "ran", "answers": answers})
"""


def run(source, inputs, out="y", names=None):
    """The stage reached and one answer per input, read from the variable `out`.

    `names` are the only built-ins the program is given; None gives it all of them. Expected
    values never enter the child.
    """
    job = json.dumps({"source": source, "inputs": inputs, "out": out, "names": names})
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
