# Gemini Helium Medium through Antigravity

Gemini Helium Medium on the one-reply environments from `worlds/bench/extra.py`, run through the
Antigravity command line on a Google AI subscription instead of the Gemini API:

```
ANTIGRAVITY_LOG=evals/antigravity/usage.log \
uv run --frozen --all-extras python -m worlds.bench.extra \
  "command:python -m worlds.bench.antigravity_strict gemini-helium-medium" \
  --env sudoku1000 --output evals/antigravity --parallel 2
```

and the same with each other `--env`. Scores are in [results.md](results.md).

- Antigravity 1.6.2, signed in to a Google AI plan. No API key was used, so cost reads $0.00.
- Antigravity is sent no pictures, so the model opens each request picture with `read_file`. The
  strict runner fails any reply that called anything else. Four Maze rounds were failed this way
  (`write_file` once, `run_command` three times) and count as losses.
- Megaminx is incomplete: the three 40-turn rounds hit the plan's weekly limit and are not saved.
- Timed Reply's 25 seconds include Antigravity's start-up.
- Lip Read and Retro here are the drawn tiers, not the real-footage rounds shown on the site.
- Not run: Mirror, Cups, HotelRoomQuake, and the real-footage Lip Read and Retro rounds.
- Every row lists its `requests`; what each one sent is in `replies/inputs/`. The pictures are
  kept only for the first attempt of each environment that has a site page, which is what
  `site/scripts/calls.py` copies into the site.
