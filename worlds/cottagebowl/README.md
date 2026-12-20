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

## Real footage (`Whim/CottageBowlReal-v0`)

Put shuffled stills from a real video of a cottage cheese bowl being made back in the order they were cooked. The observation is 4, 6 or 8 stills of 384x480, all from one video, in a shuffled order. The agent submits the stills' numbers from the first thing that happened to the last, once. Naming a still twice loses.

```python
env = gym.make("Whim/CottageBowlReal-v0", stills=6)
pictures, info = env.reset(seed=0)   # (6, 480, 384, 3) and the task wording
_, reward, *_, verdict = env.step([3, 0, 5, 1, 4, 2])
```

**The footage is not in this repository.** `real/clips.json` holds three TikTok addresses, the time of each still and which stills come before which. The video is fetched with yt-dlp the first time a clip is needed, the stills are cut with ffmpeg, and they are kept in `~/.cache/whim/cottagebowl` (set `WHIM_CLIPS` to move it). Install both with `pip install 'whimsical-rl[cottage]'`, and fetch all three ahead of time with `python -m worlds.cottagebowl.real`. The videos belong to their makers: [chelseasmessyapron](https://www.tiktok.com/@chelseasmessyapron/video/7480918762871409951), [noaawilliams_](https://www.tiktok.com/@cookingwithnoa/video/7483094511825014036) and [ketorecipes](https://www.tiktok.com/@ketorecipes/video/7501131669794032942). If one is taken down or changed, that clip stops working; each still is checked against a recorded 64-bit fingerprint, and a mismatch is refused.

**The order is the cooking, not the video.** These videos open with the finished bowl and show the steps out of order, so a still's time in the video does not settle anything. `real/clips.json` instead lists chains that the food itself fixes: sweet potato is raw, then seasoned, then roasted, then in the bowl; beef is raw, then browned, then in the bowl; the bowl gains one topping at a time. Two stills on different chains, such as raw beef and raw sweet potato, may come in either order, and any answer that keeps every fixed pair wins. Rounds are redrawn until at most one order in 24 would win, so a round of four stills always has exactly one right order.

**Finer rounds (`finer=True`).** These show 6 or 8 stills from inside one unbroken take, a fraction of a second apart: roasted cubes piling into a bowl, raw cubes poured on a tray and then oiled and spiced, sweet potato and then beef spooned in, toppings added, a baked sweet potato slit open, an avocado twisted in half. Nothing is edited inside a take, so here the stills' times are the order and exactly one order wins. `real/clips.json` lists six takes of eight moments each, two per video, spanning 1.2 to 2.4 seconds. This asks how far along a pour or a cut is; it does not ask about doneness, because none of the three videos shows food cooking over time.

**Scoring.** The reward is 1 for an order that keeps every fixed pair and 0 otherwise. The verdict also gives the share of fixed pairs kept. `worlds.cottagebowl.real.replay(seed, order, stills=6)` grades a saved answer on the same stills (add `finer=True` for a finer round).

**Limits.** There are three videos, 37 stills and 48 moments inside takes, and I chose them and wrote the chains by eye. Some neighbouring moments differ only by a few cubes or the angle of a spoon, and nobody else has checked that a person can order them. The pixels depend on which encoding TikTok serves, so two machines can see slightly different stills of the same frame. The frames are cropped to leave out one video's captions.

**Benchmark.** `python -m worlds.bench` runs it as `cottagebowl_real`: three tiers (4, 6 and 8 stills) of six rounds each, with seeds chosen so every tier draws each video twice, and two finer tiers (`6-finer`, `8-finer`) of six rounds each, one per take. The model gets the task text and the stills as pictures numbered from 1, has no tools, and answers once with a list of the numbers. A list that is not each number exactly once scores 0.

**How models do.** Six rounds a tier, every tool off, the Claude models through Claude Code and the Astra models through Codex ([evals/claude-code](../../evals/claude-code/), [evals/codex](../../evals/codex/)). Wins of six:

| Tier | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 | GPT-6 Astra | GPT-6.3 Astra |
|---|---:|---:|---:|---:|---:|---:|
| `4-stills` | 6 | 6 | 6 | 6 | 6 | 6 |
| `6-stills` | 6 | 6 | 6 | 6 | 6 | 6 |
| `8-stills` | 6 | 6 | 6 | 6 | 6 | 6 |
| `6-finer` | 1 | 2 | 1 | 6 | 6 | 6 |
| `8-finer` | 0 | 1 | 3 | 5 | 4 | 6 |

Every model wins every round on the three coarse tiers, so they are solved and tell no two models apart. The finer tiers separate Haiku, Sonnet and Opus from the rest, but GPT-6.3 Astra wins all 12 rounds and Fable 5.2 wins 11. Most losses are close: 18 of the 31 lost rounds have exactly one pair of stills the wrong way round. No call failed, timed out or was refused, and all 180 saved attempts regrade to the same score. No control was run with the pictures blanked or swapped; guessing wins at most one round in 24 on the coarse tiers, one in 720 on `6-finer` and one in 40,320 on `8-finer`. The Claude runs and the Astra runs fetched the videos on different machines.
