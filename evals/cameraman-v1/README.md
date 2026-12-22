# Cameraman with a moving camera

`Whim/Cameraman-v1` (`worlds/cameraman/moving.py`) on the two cases and three seeds in
`worlds/bench/run.py`, run through the Claude Code and Codex command lines on subscriptions,
with every tool switched off:

```
env -u ANTHROPIC_API_KEY -u ANTHROPIC_AUTH_TOKEN \
  uv run --frozen --all-extras python -m worlds.bench.run \
  "command:python -m worlds.bench.claude_code claude-opus-5-5" \
  "command:python -m worlds.bench.claude_code claude-sonnet-5-5" \
  --env cameraman --output evals/cameraman-v1/claude-code

uv run --frozen --all-extras python -m worlds.bench.run \
  "command:python -m worlds.bench.codex gpt-6.3-astra" \
  "command:python -m worlds.bench.codex gpt-6-astra" \
  --env cameraman --output evals/cameraman-v1/codex
```

| Model | Mean score over 6 attempts |
|---|---:|
| GPT-6.3 Astra | 0.78 |
| Claude Opus 5.5 | 0.42 |
| Claude Sonnet 5.5 | 0.20 |
| GPT-6 Astra | 0.10 |

The camera path taken from the real video scores 0.89 and one locked camera per cut 0.64.

The score is how closely the drawn dancer sits where the real dancer does on every frame. It is
not a pixel comparison. Claude Haiku 5.5 and Claude Fable 5.2 have not been run. The Cameraman
rows in `evals/bench` are from `Whim/Cameraman-v0` and are not comparable.
