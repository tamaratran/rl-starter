# Cameraman with a moving camera

`Whim/Cameraman-v1` (`worlds/cameraman/moving.py`) on the two cases and three seeds in
`worlds/bench/run.py`, run through the Codex, Claude Code and Antigravity command lines on
subscriptions:

```
uv run --frozen --all-extras python -m worlds.bench.run \
  "command:python -m worlds.bench.codex gpt-6.3-astra" \
  --env cameraman --output evals/cameraman-v1/codex

env -u ANTHROPIC_API_KEY -u ANTHROPIC_AUTH_TOKEN \
  uv run --frozen --all-extras python -m worlds.bench.run \
  "command:python -m worlds.bench.claude_code claude-fable-5-2" \
  --env cameraman --output evals/cameraman-v1/claude-code

ANTIGRAVITY_LOG=evals/cameraman-v1/antigravity/usage.jsonl \
  uv run --frozen --all-extras python -m worlds.bench.run \
  "command:python -m worlds.bench.antigravity_strict gemini-helium-medium" \
  --env cameraman --output evals/cameraman-v1/antigravity
```

| Model | Mean score over 6 attempts | Tools |
|---|---:|---|
| GPT-6.3 Astra | 0.78 | Off |
| Claude Fable 5.2 | 0.58 | Off |
| Gemini Helium (medium) | 0.57 | `read_file` on its own pictures only |

The camera path taken from the real video scores 0.89 and one locked camera per cut 0.64.

Codex and Claude Code run with every tool switched off. Antigravity cannot: it takes no pictures
in the request and its tools cannot be removed, so the model reads each picture with `read_file`
and `worlds/bench/antigravity_strict.py` fails any call that used another tool or read another file.
`antigravity/usage.jsonl` lists the tools of every call; all 174 are `read_file` only. Its six
`ERROR` lines are calls that hit the plan's five-hour limit and were run again after it reset.

The score is how closely the drawn dancer sits where the real dancer does on every frame. It is
not a pixel comparison. Earlier runs of Claude Opus 5.5 (0.42), Claude Sonnet 5.5 (0.20) and
GPT-6 Astra (0.10) are kept beside these. The Cameraman rows in `evals/bench` are from
`Whim/Cameraman-v0` and are not comparable.
