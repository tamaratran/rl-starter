# Maze, Shuffle, Keysound and Poker Showdown

Six models on the four environments that do not fit the one-image benchmark. The table is [results.md](results.md); each `<model>.jsonl` has one graded attempt per line with its verdict, tokens and cost.

```sh
uv run --frozen --all-extras python -m worlds.bench.extra anthropic:claude-opus-5-5 --take ~/takes/phone
uv run --frozen --all-extras python -m worlds.bench.extra     # rewrite results.md from the saved runs
```

Replies are saved by exact request, so repeating a command regrades the saved replies without an API key. Keysound needs `--take`, a folder built by `python -m worlds.keysound.public` from the public recordings; it is skipped without one.

## What each model is sent

| Environment | Attempts | Input | Answer |
|---|---:|---|---|
| Maze | 12 | The drawing as text, at four sizes from 672 to 401,802 characters, seeds 0 to 2 | The walk as U/D/L/R letters |
| Shuffle | 20 | Every frame as its own picture, for 3 cards and 5 swaps (18 frames) and 5 cards and 20 swaps (63 frames), seeds 0 to 9 | One place number |
| Keysound | 2 | Spectrogram pictures: 18 of labelled practice typing, then 4 of the 70 keys to name | The keys, scored by the share recovered |
| Poker Showdown | 4 | One call per hand with that hand's masked storyboard and every earlier hand and reveal | 0 or 1 |

Every call gets one reply of up to 16,384 tokens and no retries.

## Limits

- **Maze replies were cut off.** 27 of the 72 maze attempts used the whole 16,384-token reply without submitting a walk and count as losses, including every Claude attempt at 25x40 and 60x100. Those sizes are untested at a larger limit.
- **Keysound is a picture of the sound.** None of these models was sent audio. Chance is about 4% per key.
- **Poker is four hands of a televised match** that is split two hands each, so chance is 50% and a model may know the match.
- **Shuffle** chance is 33% with 3 cards and 20% with 5.
