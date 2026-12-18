# Cups through Claude Code

These are the 24 Cups attempts per model (four variants, six seeds each) from
`worlds/bench/extra.py`, run through Claude Code instead of the Anthropic API:

```
uv run --frozen --all-extras python -m worlds.bench.extra \
  "command:python -m worlds.bench.claude_code claude-haiku-5-5" \
  --env cups --output evals/claude-code --parallel 2
```

and the same for `claude-sonnet-5-5`, `claude-opus-5-5` and `claude-fable-5-2`.

How these runs differ from the API runs in `evals/extra`:

- They went through Claude Code 2.1.348, signed in to a Claude Max subscription. No API key was used.
- The model had no tools: no built-in tools, connectors, skills or settings files. Its only action
  was the structured reply that carries the answer.
- Claude Code chose the reply limit and the thinking settings. The benchmark's `max_tokens` is not
  passed on.
- The system prompt is one line from the adapter asking for the structured reply.
- Token cost is not billed per call, so the cost row in `results.md` reads $0.00. Usage counts
  against the subscription's 5-hour and 7-day windows instead.

Because of these differences the scores are not directly comparable with the API runs in
`evals/extra`.

The prompt, the frames (every frame as its own picture) and the grading are the same as in
`evals/extra`. `results.md` is the table; the `.jsonl` files hold one row per attempt and `replies/`
holds the saved replies. Each saved pick was replayed in the simulator and gave the saved score.
