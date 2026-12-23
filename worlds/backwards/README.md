# Backwards

Write Python code in reverse. Each of the twelve tasks (a stack machine, a spreadsheet, a small Lisp, legal chess moves, ...) takes a function of roughly 50 to 100 lines, submitted last character first. The task appears as an image and as text. The submission is reversed once and run on nine inputs in a separate process; eight of them are hidden and drawn from the episode seed. Every input must match the reference answer to win. `mode="forward"` grades the same task written normally, for comparison.

![A reversed submission is written, flipped and graded](preview.gif)

```python
env = gym.make("Whim/Backwards-v0")
image, info = env.reset(seed=1, options={"task": "stack-machine", "mode": "reversed"})
*_, verdict = env.step(program[::-1])
```

Ask a worker for all twelve tasks in both modes, or regrade the saved replies without calling a model. The workers answer through Claude Code (`fable`) or Codex (`astra`) signed in to a subscription, with every tool off:

```sh
uv run --frozen --all-extras python -m worlds.backwards.evaluate
uv run --frozen --all-extras python -m worlds.backwards.evaluate --workers fable --recorded
```

Fable solved 11 of 12 reversed and 12 of 12 forward; its programs run 46 to 94 lines. Reversed, out of 12 in the [benchmark](../../evals/bench/): Fable 5.2 10, Opus 5.5 6, Sonnet 5.5 3, Haiku 5.5 3, GPT-6.3 Astra 6, GPT-6 Astra 2. Every model solved all 12 written forward. [Saved programs and verdicts](../../evals/backwards/runs.jsonl) · [Tasks](tasks.py) · [Reference answers](references.py)
