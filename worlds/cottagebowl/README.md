# Cottage Bowl (`Whim/CottageBowl-v0`)

Cook, interleave, rest, prep and layer a **2-bowl** hot-and-cold cottage cheese ticket from visual kitchen cues only — no numeric thermometer or doneness readouts.

## Rules
- **Two bowls, one skillet, tight budget (`20` steps)**: Switch between Bowl #1 and Bowl #2 (`switch_bowl`) and interleave bowl/prep moves while the pan cools passively.
- **Visual-only whey detection**: After scooping `creamy` or `lean` cottage cheese, inspect the bowl for a shimmering pale-yellow whey puddle; call `drain_bowl` only when whey is present.
- **Visual-only heat & carryover physics**:
  - `gentle sear` items burn faster than `hard sear` items.
  - Non-heat actions click the burner off, cool the skillet passively, and add `+1` carryover doneness if the skillet was scalding.
  - Soft white-gray steam = warm and safe to plate; red-orange heat waves + sparks = scalding (plating curdles the cottage cheese!).
  - Golden crust with sear stripes = done; black char + gray smoke = burnt.
- **Fresh & finisher order**: Call `prep_fresh` before `plate_fresh`, and `add_finish` **last** on each bowl so crunchy/drizzle finishers stay crisp.

## Actions (`15` discrete moves)
`scoop_creamy`, `scoop_lean`, `drain_bowl`, `pan_item_1`, `pan_item_2`, `heat_low`, `heat_med`, `heat_high`, `rest_pan`, `plate_pan`, `prep_fresh`, `plate_fresh`, `add_finish`, `switch_bowl`, `serve`.

## Benchmark
```sh
uv run --frozen --extra bench python -m worlds.bench claude-code:claude-sonnet-5-5 --env cottagebowl
```
