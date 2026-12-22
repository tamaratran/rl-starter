# Model benchmark

Every model plays the same 78 attempts once. The simulator grades each one, and the results here are regraded from the saved replies whenever the run command is repeated.

![Score against cost per attempt](pareto.svg)

## What an attempt is

1. The environment is reset with a fixed seed and rendered to one PNG.
2. The model receives the PNG, the objective and the legal controls, and returns one plan through a structured tool call. It gets one reply of up to 16,384 tokens and no retries or feedback. That reply tool is the only tool: no code, shell, search or files. Runs through a subscription use `worlds.bench.claude_code` and `worlds.bench.codex`, which switch every tool off and refuse to answer otherwise.
3. A fresh simulator executes the plan and returns win or loss. A missing or malformed plan is a loss.

Cameraman is the exception to one reply per attempt, because a camera operator looks before filming. On each of the six cuts the model sees the original frame beside its camera view and sends a pan, tilt and zoom. It may look at up to eight settings per cut, with its earlier looks at that cut shown again, and the one it marks `record` (or the eighth) is filmed. Each look is a separate call with the same tools-off harness, so an attempt takes 6 to 48 calls and its cost is their sum.

| Attempts | Source |
|---|---|
| 54 | Nine environments, 18 task variants, seeds 970101 to 970103 |
| 24 | Backwards: 12 exercises that take a 50 to 100 line function, each written forward and reversed |

Keysound is not included because its observation is audio.

## How the numbers are computed

- **Score** is the win rate within each of the ten environments, then the plain average of those ten rates. An environment with six attempts counts as much as one with 24.
- **Cost** is input and output tokens at the list prices in [prices.json](../../worlds/bench/prices.json), averaged over the 78 attempts.
- **Frontier** marks a model when no other model has both a score at least as high and a cost at least as low.

## Limits

- The Backwards attempts were run through Claude Code and Codex on subscriptions (rows marked `"harness"`), not the APIs: the harness picks the reply limit and thinking settings, and no tokens or cost are recorded, so each model's cost is the average over its other attempts. Three of Haiku 5.5's reversed attempts were refused by the provider and one of GPT-6 Astra's timed out; they count as losses.
- Three seeds per variant is a small sample; differences of a few points between models are within noise.
- One planning call from one image is a narrow harness. Models that act step by step with feedback can score differently; the `command:` provider exists to test that.
- Some replies still ran out of the 16,384-token limit before submitting a plan and count as losses: 9 for Sonnet 5.5, 6 each for Fable 5.2 and Haiku 5.5, 1 for Opus 5.5.
- Cameraman passes only when all six cuts are within 4.5% of the frame. The dancers are ray-traced 3D figures in a 3D office. GPT-6.3 Astra passed 5 of 6 attempts and Fable 5.2 passed 1; the others passed none. Cuts matched of 36: GPT-6.3 Astra 34, Fable 5.2 24, GPT-6 Astra 18, Sonnet 5.5 14, Opus 5.5 9, Haiku 5.5 2. Most misses are the zoom, and some are the wrong dancer.

## Files

- `<model>.jsonl`: one graded attempt per line with actions, verdict, tokens and cost.
- `replies/`: the saved model replies, keyed by the exact request.
- `replays/`: a video of each model's first seed on every task variant, written by `python -m worlds.bench.replays`.
- `results.json`, `results.md`, `pareto.svg`: written by `python -m worlds.bench.site`.

## Reproduce

```sh
uv run --frozen --extra bench python -m worlds.bench.run anthropic:claude-haiku-5-5 anthropic:claude-sonnet-5-5 anthropic:claude-opus-5-5 anthropic:claude-fable-5-2
uv run --frozen --extra bench python -m worlds.bench.site
```

With the saved replies present, the first command needs no API key. That holds for every environment but Backwards, whose saved replies are keyed to the subscription harnesses: the command above would ask the APIs for it again and replace those rows. To replay Backwards from its saved replies, run it under the names it was recorded with into a scratch folder that shares the replies:

```sh
mkdir -p /tmp/backwards && ln -s "$PWD/evals/bench/replies" /tmp/backwards/replies
uv run --frozen --extra bench python -m worlds.bench.run claude-code:claude-fable-5-2 codex:gpt-6.3-astra --env backwards --output /tmp/backwards
```
