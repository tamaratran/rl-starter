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

## Environment categories

Classify the **specific variant the model plays** by its input and actions. A site replay, walkthrough or reference clip can show more than the model saw. Set `category` in [envSpecs.json](site/src/data/envSpecs.json) for every site ID and update this inventory when adding or changing a task.

| Category | Site IDs | Input and replay rules |
|---|---|---|
| Interactive 3D (`interactive`) | `cameraman`, `concert3d`, `cottagebowl3d`, `dockyard3d`, `grocery3d`, `hotelquake`, `labyrinth`, `mirror`, `spacewalk3d` | Actions change a physical simulation and return new views. Replay the actual moves. Cameraman uses real dance footage as a target while the model controls a simulated camera. |
| Predictive media (`predictive`) | `bags`, `cups`, `eyeread`, `geoguesser`, `hotelreal`, `keysound`, `lipread`, `penread`, `poker`, `retro`, `vinyl` | Infer an answer from fixed media. Show the source and the actual input, keep reveals out of the prompt and input clip, and show answers separately. Never add a synthetic 3D replay or walkthrough. |
| Digital (`digital`) | `alarm`, `backwards`, `longword`, `maze`, `sudoku1000`, `timedreply` | Solve a puzzle, produce an answer or use a simulated screen. Keep model tools disabled. A 3D visualization is for visitors only. Maze receives the full text grid and submits one walk. |

The site uses the real variants of Cups, Keysound, LipRead and Retro (see [calls.py](site/scripts/calls.py)). Keysound receives spectrograms of recorded typing and Geoguesser receives a photo. Vinyl belongs with predictions by design. Its real video is a reference and the model receives a generated groove image. The optional `real` field only describes media displayed on the page.

Additional Gym registrations in [worlds/__init__.py](worlds/__init__.py), omitting `Whim/` and the default `-v0` suffix:

| Category | Additional environments |
|---|---|
| Interactive 3D | Cameraman-v0, Cameraman-v1, HotelRoom, LabyrinthLine, PocketCube, Rubik |
| Predictive media | CottageBowlReal, Keysound, LipReadNASA, VoiceLieReal |
| Digital | Codetalk, CottageBowl, Cups, Dockyard, GroceryCheckout, HotelCheckout, LipRead, Marble, OneHand, Pandemic, ProofGame, Retro, Shop, Spacewalk, Store, Sudoku, VoiceLie |

The digital row includes older 2D simulations and generated puzzles. For example, `Whim/Cups-v0` plays a rendered shuffle, while the site uses `Whim/CupsReal-v0`. Larger sizes inherit the category of their base task.

**Benchmark runs use no model tools in any category.** Keep shell, code execution, browsing, MCP and external tools disabled. The harness collects structured answers (including `submit_plan`) and applies allowed actions in the simulator. For Last Alarm, [play.py](worlds/alarm/play.py) passes the JSON action to the hub and returns its next screen. Use this path for the benchmark.

## Agent tasks (`worlds/agent`)

Only use this separate tool-enabled mode for interactive 3D experiments. Codex on the ChatGPT subscription gets a shell in a fresh offline E2B VM plus the world's own tools. The runner downloads an answer file and grades it outside the VM (`python -m worlds.agent run <task module> <model> --round N`). Keep these attempts in `evals/<task name>/` and out of benchmark and site scores. The existing `worlds/alarm/agent.py` experiment exposes a shell and hub tools. Exclude it from digital evaluations.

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
- GPT-6.1 Terra results live in `evals/codex/`, `evals/bench/` and `evals/cameraman-v2/codex/` as `command-codex-gpt-6.1-terra.jsonl`, plus `evals/alarm/`.
- Cameraman scores on the site are `evals/cameraman-v2/`: the camera paths saved in `evals/cameraman-v1/`, graded again by `Whim/Cameraman-v2` (`python -m worlds.cameraman.regrade`), not new model runs.
- Per-model simulation clips live at `site/public/rl/models/<env>/<model-slug>.mp4` and are referenced from `site/src/data/envRuns.json`.

## Per-model replay clips

Check `site/src/data/envRuns.json` for current clip coverage across the three models. Follow the category rules above. A predictive result clip can show the source and the model's prediction. Keep every submitted answer visible, including empty and failed attempts. For Terra's `cottagebowl3d` clip use seed 5 to match the ticket in the page input.

When adding a new model clip, place the H.264 `yuv420p` `.mp4` at `site/public/rl/models/<env>/<model-slug>.mp4` and add its `score`, `wins`, `attempts`, `video`, and `won` fields in `site/src/data/envRuns.json`.

## Answer panel (`correct` in `site/src/data/envInputs.json`)

Every environment page shows an "Answer" panel between the input and the model results.

- Text answers come from `site/scripts/correct.py`.
- Where the result is a run, `site/scripts/winning.py` plays one that the environment grades as a win and films it to `site/public/rl/correct/<env>.mp4`. Cameraman's clip is the real camera's path (about 94%), not a win; where `correct.score` is below 1 the page shows every score as a share of it, so that panel reads 100%; Timed Reply's shows a 25.0 s reply that no model made.
- Rerun the script when an environment's shown round, grading or film changes.

## Environment specs (`site/src/data/envSpecs.json`)

Every id in `site/src/data/worlds.ts` needs one entry here. The site shows one environment page at a time (`site/src/pages/RlEnv.tsx`, with Previous and Next; `/` opens the first one); it shows this entry above the results.

- `category`: `interactive`, `predictive` or `digital` per [Environment categories](#environment-categories).
- `kind`: the turn format. Use `world` for new views after actions, `virtual` for screen interaction and `oneshot` for one answer per input. Both predictive and digital tasks can be one-shot.
- `objective`: what counts as a win, in one sentence.
- `given`: what the model receives each look. Only list what the prompt and pictures in `envInputs.json` really contain; never viewer-only overlays such as a top-down map.
- `actions`: every action the environment accepts, with its limits, taken from the environment's code. These are the environment's own commands; evaluated models have no tool access.
- `turns`: how many actions per look and in total.
- `accepted` (optional): for a task scored against a fixed answer set, the answers that score in each round (`title`, `columns`, `rounds`). Longword's come from `worlds.longword.longest(rule, keys)` for the 24 rounds in `worlds/bench/extra.py`.

Update the entry whenever an environment's prompt, actions or limits change.
