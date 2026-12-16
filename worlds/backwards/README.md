# Backwards

Write a working Python function last character first. The task appears as an image and as text. The submission is reversed once and run on nine inputs in a separate process; eight of them are hidden and drawn from the episode seed. Every input must match the reference answer to win. `mode="forward"` grades the same task written normally, for comparison.

![A reversed submission is written, flipped and graded](preview.gif)

```python
env = gym.make("Whim/Backwards-v0")
image, info = env.reset(seed=1, options={"task": "merge-intervals", "mode": "reversed"})
*_, verdict = env.step(program[::-1])
```

Ask the frozen workers for all twelve tasks in both modes, or regrade the saved replies without an API key:

```sh
uv run --frozen --extra players --with requests python -m worlds.backwards.evaluate
uv run --frozen --extra players --with requests python -m worlds.backwards.evaluate --workers fable --recorded
```

Fable solved 12 of 12 in each mode. [Saved programs and verdicts](../../evals/backwards/runs.jsonl) · [Tasks](tasks.py)
