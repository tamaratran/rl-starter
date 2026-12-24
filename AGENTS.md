# Repository Guidelines

## Canonical Model Lineup

Evaluations, charts, and the Whimsical Bench site (`site/`, served at whimsicalbench.com) use **only 3 models**:

| Display Name | Model Target (`worlds.bench`) | Provider | Notes |
|---|---|---|---|
| GPT-6.3 Astra | `openai:gpt-6.3-astra` | OpenAI | Rows with saved inputs were run on the ChatGPT subscription through Codex (`worlds/bench/codex.py`), tools off |
| Claude Fable 5.2 | `anthropic:claude-fable-5-2` | Anthropic | Rows with saved inputs were run on the Claude subscription through Claude Code (`worlds/bench/claude_code.py`), tools off |
| GPT-6.1 Terra | `codex:gpt-6.1-terra` | OpenAI | Run on the ChatGPT subscription through Codex (`worlds/bench/codex.py`), tools off |

- Do not run or re-add retired models (`gpt-6-astra`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`) to benchmark results, tables, or site exports.
- Gemini Helium Medium left the lineup when its Google AI subscription quota ran out; its saved runs stay in `evals/bench/antigravity-gemini-helium-medium.jsonl` and `evals/antigravity/` but are not shown on the site.

## Agent tasks (`worlds/agent`)

Interactive environments can also be run as agent tasks: Codex, on the ChatGPT subscription, gets a shell in a fresh E2B VM with no internet, plus the world's own tools; its answer is a file downloaded from the VM and graded outside it (`python -m worlds.agent run <task module> <model> --round N`). Attempts are saved in `evals/<task name>/`. One-shot environments (Maze, Longword and the like) stay tools off. Agent-task scores are not on the site yet.

| Task module | One attempt | `--round` | Answer file |
|---|---|---|---|
| `worlds/cameraman/agent.py` | The whole dance | none | `camera.json`, written by the agent |
| `worlds/grocery3d/agent.py` | The six benchmark shops | none | `lanes.json`, written by the agent |
| `worlds/mirror/agent.py` | Three cubes (2, 6 and 25 turns) | none | `turns.json`, sealed |
| `worlds/concert3d/agent.py` | One walk in one hall | 0 to 5 | `walk.json`, sealed |
| `worlds/dockyard3d/agent.py` | One live drive | 0 to 8 | `drive.json`, sealed |
| `worlds/spacewalk3d/agent.py` | One walk | 0 to 5 | `walk.json`, sealed |
| `worlds/labyrinth/agent.py` | One board | 0 to 5 | `board.json`, sealed |
| `worlds/hotelroom/agent.py` | One room (six shaking, three quiet) | 0 to 8 | `stay.json`, sealed |
| `worlds/cottagebowl3d/agent.py` | One shift of 200 moves in one kitchen | 0 to 5 | `shift.json`, sealed |
| `worlds/alarm/agent.py` | One hub | 0 to 4 | `hub.json`, sealed |

A sealed file is written by the world's tool as the agent acts and signed with a key kept on the machine running the attempt (`~/.whimsical-bench/`), so the agent cannot practise in the live world and hand in a different list; such an attempt can only be graded on that machine.

## No-pictures baseline

Before a picture environment's score goes on the site, run it once with the pictures taken away (`worlds/bench/blind.py`, results in `evals/blind/README.md`). If the score barely drops, the prompt gives the answer away: fix the prompt or drop the rounds, do not publish the score.

## Whimsical Bench Site (`site/`)

The site is a standalone Vite app in `site/`: `cd site && npm install && npm run dev`. Vercel builds it with `site` as the root directory.

Whimsical Bench (`whimsicalbench.com` / `/rl` / `/env/:id`) shows **only 3 models**:

| Display Name | Short Label | Slug | Provider | `rl-starter` Harness / Model ID |
|---|---|---|---|---|
| GPT-6.3 Astra | GPT-6.3 | `gpt-6.3-astra` | `openai` | `openai:gpt-6.3-astra` |
| Claude Fable 5.2 | Fable 5.2 | `claude-fable-5-2` | `anthropic` | `anthropic:claude-fable-5-2` |
| GPT-6.1 Terra | Terra | `gpt-6.1-terra` | `openai` | `codex:gpt-6.1-terra` |

- Do not add or re-introduce retired models (`gpt-6-astra`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`) to `site/src/data/envRuns.json`, `site/src/data/worlds.ts`, or `site/public/rl/models/`.
- GPT-6.1 Terra results live in `evals/codex/`, `evals/bench/` and `evals/cameraman-v2/codex/` as `command-codex-gpt-6.1-terra.jsonl`, plus `evals/alarm/` and `evals/jigsaw/`.
- Cameraman scores on the site are `evals/cameraman-v2/`: the camera paths saved in `evals/cameraman-v1/`, graded again by `Whim/Cameraman-v2` (`python -m worlds.cameraman.regrade`), not new model runs.
- Per-model simulation clips live at `site/public/rl/models/<env>/<model-slug>.mp4` and are referenced from `site/src/data/envRuns.json`.

## Per-Model Replay Clip Coverage (19 Simulation Environments)

Goal: all 19 simulation environments have rendered `.mp4` replay clips for all 3 canonical models.

- **Complete (11/19 — all 3 models):** `alarm`, `cameraman`, `concert3d`, `dockyard3d`, `grocery3d`, `hotelquake`, `jigsaw`, `labyrinth`, `pyraminx`, `spacewalk3d`, `timedreply`. `cottagebowl3d` also has all three. Each GPT-6.1 Terra clip is its first saved attempt, except `cottagebowl3d`, which uses seed 5 to match the ticket in the page input.
- **Missing GPT-6.1 Terra (GPT-6.3 Astra + Claude Fable 5.2 ready):** `cups`, `eyeread`, `geoguesser`, `lipread`, `longword`, `retro`, `sudoku1000`, `vinyl`. Their pages show each model's saved answer as text, so no clip is shown for any model there.
- **Single-replay environments (8 — no per-model simulation clips):** `backwards`, `bags`, `hotelreal`, `keysound`, `maze`, `megaminx`, `mirror`, `poker`

When adding a new model clip, place the H.264 `yuv420p` `.mp4` at `site/public/rl/models/<env>/<model-slug>.mp4`, add its `score`, `wins`, `attempts`, `video`, and `won` fields in `site/src/data/envRuns.json`, and update the checklist above.

## Answer panel (`correct` in `site/src/data/envInputs.json`)

Every environment page shows an "Answer" panel between the input and the model results.

- Text answers come from `site/scripts/correct.py`.
- Where the result is a run, `site/scripts/winning.py` plays one that the environment grades as a win and films it to `site/public/rl/correct/<env>.mp4`. Cameraman's clip is the real camera's path (about 94%), not a win; where `correct.score` is below 1 the page shows every score as a share of it, so that panel reads 100%; Timed Reply's shows a 25.0 s reply that no model made.
- Rerun the script when an environment's shown round, grading or film changes.

## Environment specs (`site/src/data/envSpecs.json`)

Every id in `site/src/data/worlds.ts` needs one entry here. The site shows one environment page at a time (`site/src/pages/RlEnv.tsx`, with Previous and Next; `/` opens the first one); it shows this entry above the results.

- `kind`: `world` (the model is put in a 3D or physical world, acts, and gets a new picture), `virtual` (the model works a screen the same way), or `oneshot` (the model is shown the input once and gives one answer).
- `objective`: what counts as a win, in one sentence.
- `given`: what the model receives each look. Only list what the prompt and pictures in `envInputs.json` really contain; never viewer-only overlays such as a top-down map.
- `actions`: every action the environment accepts, with its limits, taken from the environment's code. These are the environment's own commands; evaluated models have no tool access.
- `turns`: how many actions per look and in total.
- `accepted` (optional): for a task scored against a fixed answer set, the answers that score in each round (`title`, `columns`, `rounds`). Longword's come from `worlds.longword.longest(rule, keys)` for the 24 rounds in `worlds/bench/extra.py`.

Update the entry whenever an environment's prompt, actions or limits change.
