# Repository Guidelines

## Canonical Model Lineup

Evaluations, charts, and the Whimsical Bench site (`tamaratran/minimalist-personal-site`) use **only 3 models**:

| Display Name | Model Target (`worlds.bench`) | Provider | Notes |
|---|---|---|---|
| GPT-6.3 Astra | `openai:gpt-6.3-astra` | OpenAI | Direct API |
| Claude Fable 5.2 | `anthropic:claude-fable-5-2` | Anthropic | Direct API |
| Gemini Helium Medium | `antigravity:gemini-helium-medium` | Google | Run via Antigravity CLI (`worlds/bench/antigravity.py`) on Google AI subscription |

- Do not run or re-add retired models (`gpt-6-astra`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`) to benchmark results, tables, or site exports.
- Core 9 results for Helium Medium live in `evals/bench/antigravity-gemini-helium-medium.jsonl`; cached Extra replies live in `evals/extra/replies/`.
