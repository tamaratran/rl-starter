# Repository Guidelines

## Canonical Model Lineup

Evaluations, charts, and the Whimsical Bench site (`site/`, served at whimsicalbench.com) use **only 4 models**:

| Display Name | Model Target (`worlds.bench`) | Provider | Notes |
|---|---|---|---|
| GPT-6.3 Astra | `openai:gpt-6.3-astra` | OpenAI | Rows with saved inputs were run on the ChatGPT subscription through Codex (`worlds/bench/codex.py`), tools off |
| Claude Fable 5.2 | `anthropic:claude-fable-5-2` | Anthropic | Rows with saved inputs were run on the Claude subscription through Claude Code (`worlds/bench/claude_code.py`), tools off |
| GPT-6.1 Terra | `codex:gpt-6.1-terra` | OpenAI | Run on the ChatGPT subscription through Codex (`worlds/bench/codex.py`), tools off |
| Gemini Neon Low | `command:python -m worlds.bench.antigravity_strict gemini-neon-low` | Google | Run on the Google AI subscription through the Antigravity CLI (`worlds/bench/antigravity_strict.py`), tools off. Antigravity cannot be sent pictures, so the model opens each picture file itself; an attempt that calls anything else is thrown out. Rows are in `evals/neon/`, `evals/grocery3d/`, `evals/bagsreal/` and `evals/alarm-room/` |

- Do not run or re-add retired models (`gpt-6-astra`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`) to benchmark results, tables, or site exports.
- Gemini Helium Medium left the lineup when its Google AI subscription quota ran out; its saved runs stay in `evals/bench/antigravity-gemini-helium-medium.jsonl` and `evals/antigravity/` but are not shown on the site.

## Environment categories

Classify the **specific variant the model plays** by its input and actions. A site replay, walkthrough or reference clip can show more than the model saw. Set `category` in [envSpecs.json](site/src/data/envSpecs.json) for every site ID and update this inventory when adding or changing a task.

| Category | Site IDs | Input and replay rules |
|---|---|---|
| Interactive 3D (`interactive`) | `alarm`, `cameraman`, `concert3d`, `cottagebowl3d`, `dockyard3d`, `earthquake`, `grocery3d`, `hotelroom`, `labyrinth`, `mirror`, `spacewalk3d` | Actions change a physical simulation and return new views. Replay the actual moves. Cameraman uses real dance footage as a target while the model controls a simulated camera. Last Alarm's hub stands in a rendered bedroom: each action returns a photograph of the room with the hub's new screen, plus the screen up close. Its page's walkthrough is the same Blender bedroom exported by `site/scripts/alarm_web.py` (`scenes/alarm.json`, `scenes/details/alarm.glb`); the models are only sent the photographs. |
| Predictive media (`predictive`) | `bags`, `cups`, `geoguesser`, `keysound`, `lipread`, `penread`, `poker`, `record`, `retro`, `vinyl`, `weigh` | Infer an answer from fixed media. Show the source footage at the top (no separate Input panel), keep reveals out of the prompt and input clip, and show answers separately. Never add a synthetic 3D replay or walkthrough. |
| Digital (`digital`) | `backwards`, `codetalk`, `longword`, `maze`, `onehand`, `sudoku1000`, `timedreply` | Solve a puzzle, produce an answer or use a simulated screen. Keep model tools disabled. Show the original text, board or screen and the submitted answers or actions. Do not turn digital tasks into 3D benchmarks, walkthroughs or synthetic 3D replays. Maze receives the full text grid and submits one walk. Its page shows the three 100x150 mazes (`site/scripts/maze.py`): the shortest route and each model's submitted walk are drawn on the text grid, stepped the way the environment steps them; an empty or missing walk is shown as such. |

EyeRead (`worlds/eyeread`) is not on the site: its one clip, cut from a tweet, is too small to show well and no other recording of a reader with a known page exists. Its code and saved runs stay in the repo. The site uses the real variants of Cups, LipRead and Retro (see [calls.py](site/scripts/calls.py)). Keysound uses the typed note in `worlds/keysound/takes/note` (the `keysound` `note` rows): the page plays the note's clip and sound as source footage with the answer and each model's first attempt. Its site scores are VM runs (`worlds/keysound/agent.py`, `evals/keysound-agent/`, exported by `site/scripts/keysound.py`): the model gets the phone's sound recording as a file and a shell, with no labelled practice and no world tools. The earlier tools-off runs on spectrograms of the same recording stay in `evals/` and are not shown. Geoguesser and Weigh receive a photo, and each page is a carousel of the photos with the three guesses beneath (`site/scripts/weigh.py` exports Weigh). Old Record (`record`, `worlds/record`) is a VM task like Keysound: the model gets one side of a 78 rpm record from the Internet Archive's Great 78 Project as a sound file and a shell, and writes the song's title. `site/scripts/record.py` exports its six sides; each clip is the side's sound under a strip of the archive's photograph of the disc, cut above the label so the title is not shown. Its site scores are the runs in `evals/record-agent/`, one attempt per side per model. Vinyl belongs with predictions by design. Its real video is a reference and the model receives a generated groove image. The optional `real` field only describes media displayed on the page.

Additional Gym registrations in [worlds/__init__.py](worlds/__init__.py), omitting `Whim/` and the default `-v0` suffix:

| Category | Additional environments |
|---|---|
| Interactive 3D | Cameraman-v0, Cameraman-v1, LabyrinthLine, PocketCube, Rubik |
| Predictive media | CottageBowlReal, Keysound, LipReadNASA, VoiceLieReal, Weigh |
| Digital | CottageBowl, Cups, Dockyard, GroceryCheckout, HotelCheckout, LipRead, Marble, Pandemic, ProofGame, Retro, Shop, Spacewalk, Store, Sudoku, VoiceLie |

The digital row includes older 2D simulations and generated puzzles. For example, `Whim/Cups-v0` plays a rendered shuffle, while the site uses `Whim/CupsReal-v0`. Larger sizes inherit the category of their base task.

**Use the tools-off harness for digital puzzles and predictions, and for standard benchmark runs in all categories.** Keep shell, code execution, browsing, MCP and external tools disabled. The harness collects structured answers (including `submit_plan`) and applies allowed actions in the simulator. For Last Alarm, [play.py](worlds/alarm/play.py) passes the JSON action to the hub and returns the room photograph and its next screen. The site's Last Alarm scores are these tools-off runs.

## Agent tasks (`worlds/agent`)

The site reports VM agent results for nine interactive 3D worlds. Grocery uses tools-off runs from `evals/grocery3d/` for both shop sizes, played as the rush (`worlds.grocery3d.RUSH`: walking takes time and shoppers join queues; the earlier fixed-queue runs are in `evals/grocery3d/fixed/`), and Last Alarm uses tools-off runs from `evals/alarm-room/` for its five alarms (`site/scripts/alarm.py`; `evals/alarm-room/blind/` is the no-pictures run). The `agent` field identifies the source of the displayed scores independently of the task category.

Codex (ChatGPT subscription), Claude Code (Claude subscription, `--agent claude`) or Antigravity (Google AI subscription, `--agent antigravity`) gets a shell in a fresh E2B VM with no internet, plus the world's own tools; its answer is a file downloaded from the VM and graded outside it (`python -m worlds.agent run <task module> <model> --round N`). Attempts are saved in `evals/<task name>/`. One-shot environments (Maze, Longword and the like) stay tools off. For VM results the site uses the scores and selected replay actions in `evals/agent-site.jsonl`. For rows with `"renderer":"walkthrough"`, install Chrome and run `npm ci` in `site/` before running the VM task or rebuilding clips with `site/scripts/agent_replays.py`. Use `--blind` on the VM run to withhold images and video.

| Task module | One attempt | `--round` | Answer file |
|---|---|---|---|
| `worlds/cameraman/agent.py` | The whole dance | none | `camera.json`, written by the agent |
| `worlds/grocery3d/agent.py` | The six benchmark shops | none | `lanes.json`, written by the agent |
| `worlds/mirror/agent.py` | Three cubes (2, 6 and 25 turns) | none | `turns.json`, sealed |
| `worlds/concert3d/agent.py` | One walk in one hall | 0 to 5 | `walk.json`, sealed |
| `worlds/dockyard3d/agent.py` | One live drive | 0 to 8 | `drive.json`, sealed |
| `worlds/spacewalk3d/agent.py` | One walk | 0 to 5 | `walk.json`, sealed |
| `worlds/labyrinth/agent.py` | One board | 0 to 5 | `board.json`, sealed |
| `worlds/hotelroom/agent.py` | One room to pack | 0 to 5 | `stay.json`, sealed |
| `worlds/earthquake/agent.py` | One office (six shaking, three quiet) | 0 to 8 | `stay.json`, sealed |
| `worlds/cottagebowl3d/agent.py` | One shift of 200 moves in one kitchen | 0 to 5 | `shift.json`, sealed |
| `worlds/alarm/agent.py` | One hub | 0 to 4 | `hub.json`, sealed |
| `worlds/keysound/agent.py` | The typed note's sound file | none | `keys.txt`, written by the agent |
| `worlds/record/agent.py` | One side of an old record as a sound file | 0 to 5 | `song.txt`, written by the agent |

A sealed file is written by the world's tool as the agent acts and signed with a key kept on the machine running the attempt (`~/.whimsical-bench/`), so the agent cannot practise in the live world and hand in a different list; such an attempt can only be graded on that machine.

## No-pictures baseline

Before a picture environment's score goes on the site, run it once with the pictures taken away (`worlds/bench/blind.py`, results in `evals/blind/README.md`). If the score barely drops, the prompt gives the answer away: fix the prompt or drop the rounds, do not publish the score.

## Whimsical Bench Site (`site/`)

The site is a standalone Vite app in `site/`: `cd site && npm install && npm run dev`. Vercel builds it with `site` as the root directory.

Whimsical Bench (`whimsicalbench.com` / `/rl` / `/env/:id`) shows **only 4 models**:

| Display Name | Short Label | Slug | Provider | `rl-starter` Harness / Model ID |
|---|---|---|---|---|
| GPT-6.3 Astra | GPT-6.3 | `gpt-6.3-astra` | `openai` | `openai:gpt-6.3-astra` |
| Claude Fable 5.2 | Fable 5.2 | `claude-fable-5-2` | `anthropic` | `anthropic:claude-fable-5-2` |
| GPT-6.1 Terra | Terra | `gpt-6.1-terra` | `openai` | `codex:gpt-6.1-terra` |
| Gemini Neon Low | Neon | `gemini-neon-low` | `google` | `antigravity_strict gemini-neon-low`; VM tasks with `--agent antigravity` |

- Do not add or re-introduce retired models (`gpt-6-astra`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`) to `site/src/data/envRuns.json`, `site/src/data/worlds.ts`, or `site/public/rl/models/`.
- GPT-6.1 Terra results live in `evals/codex/`, `evals/bench/` and `evals/cameraman-v2/codex/` as `command-codex-gpt-6.1-terra.jsonl`, plus `evals/alarm/` (earlier screen-only runs) and `evals/alarm-room/`.
- Cameraman grades one camera setting per frame. Each model has one take across all 155 frames. The six dancers stand in a circle around the camera's tripod (`worlds/cameraman/circle.py`); pan and tilt are degrees, and the page's walkthrough opens at the tripod's lens.
- Per-model simulation clips live at `site/public/rl/models/<env>/<model-slug>.mp4` and are referenced from `site/src/data/envRuns.json`.

## Per-Model Replay Clip Coverage

Follow the category rules above. A predictive result clip can show the source and the model’s prediction. Keep every submitted answer visible, including empty and failed attempts.

- **All four models, VM tasks:** `cameraman`, `concert3d`, `cottagebowl3d`, `dockyard3d`, `earthquake`, `hotelroom`, `labyrinth`, `mirror`, `spacewalk3d`. Show the first round for each model, except Cottage Bowl (seed 5 to match the ticket) and Mirror (all three cubes). Spacewalk clips are filmed from outside the station with the route drawn and the helmet view inset (`worlds/spacewalk3d/film.py`); the model only gets the helmet view.
- **All four models, tools off:** `alarm` (first of five alarms), `grocery3d` (first eight-lane shop), `sudoku1000`. `timedreply` has clips on disk, but its page shows each model's closest reply to 25 s as a number instead.
- **Missing GPT-6.1 Terra (GPT-6.3 Astra + Claude Fable 5.2 ready):** `cups`, `geoguesser`, `lipread`, `longword`, `retro`, `vinyl`. Their pages show each model's saved answer as text, so no clip is shown for any model there.
- **Single-replay environments (5 — no per-model simulation clips):** `backwards`, `bags`, `keysound`, `maze`, `poker`
- **Answers as text, no clips:** `record`
- **Text pages, no clips:** `onehand` and `codetalk`, titled Telephone on the site (`site/scripts/wordgames.py` exports both to `site/src/data/wordgames.json`). One Hand shows the Sudoku task (`letters sudoku`) with all six programs per model, forbidden characters marked. Codetalk shows all six rounds per model: the note, the coded messages and what the partner and guesser wrote. Claude Fable 5.2 has no Codetalk rounds because the provider's safety filter rejected the prompt; its page says so and shows no score. Gemini Neon Low has four rounds: Google's safety filter rejected the other two.

When adding a new model clip, place the H.264 `yuv420p` `.mp4` at `site/public/rl/models/<env>/<model-slug>.mp4`, add its `score`, `wins`, `attempts`, `video`, and `won` fields in `site/src/data/envRuns.json`, and update the checklist above.

## Answer panel (`correct` in `site/src/data/envInputs.json`)

Every environment page shows an "Answer" panel between the input and the model results. Timed Reply is the exception: the target is in the prompt, so it has no Answer panel. Pages that open with a walkthrough (interactive 3D) or with the input footage (predictive) have no Input panel: Answer sits in one row with the three models. Cameraman is the exception: its input is the real clip the camera has to match, so it keeps an Input panel under the walkthrough. On Vinyl and Poker the clip at the top is a reference: their models receive a drawn groove and a sheet of frames, which the page describes only in the prompt.

- Text answers come from `site/scripts/correct.py`.
- Chess Retro also draws each answer as a flat board diagram that steps through its moves and rests on the position they reach (`moves` and `boards`, added by `site/scripts/retro_boards.py`, which `correct.py` calls). The board is turned the way the camera sees it, and on the last move the squares that differ from the real position are outlined in red. An answer that is not a legal game stays as text.
- Where the result is a run, `site/scripts/winning.py` plays one that the environment grades as a win and films it to `site/public/rl/correct/<env>.mp4`. Cameraman's clip follows the tracked camera on every frame and scores 100%. Timed Reply's shows a 25.0 s reply that no model made.
- Rerun the script when an environment's shown round, grading or film changes.

## Environment specs (`site/src/data/envSpecs.json`)

Every id in `site/src/data/worlds.ts` needs one entry here. The site shows one environment page at a time (`site/src/pages/RlEnv.tsx`). Previous and Next follow `ranked` in `worlds.ts` (lowest average score first, the same order as the landing page's cards), and "All environments" returns to that environment's card. `/` is the landing page (`site/src/pages/RlHome.tsx`): four highlight clips, the description, each model's average score over the environments all three have played with its median time per attempt, and a card per environment (hardest first) with its picture or clip, first sentence and three scores, linking to its page. Card pictures are in `site/public/rl/thumbs/`. Times come from `site/scripts/times.py` (`site/src/data/envTimes.json`), which only writes a time when the saved rows reproduce the attempts and score in `envRuns.json`; rerun it when scores change. Each environment page shows this entry above the results.

- `category`: `interactive`, `predictive` or `digital` per [Environment categories](#environment-categories).
- `kind`: the turn format. Use `world` for new views after actions, `virtual` for screen interaction and `oneshot` for one answer per input. Both predictive and digital tasks can be one-shot.
- `objective`: what counts as a win, in one sentence.
- `given`: what the model receives each look. Only list what the prompt and pictures in `envInputs.json` really contain; never viewer-only overlays such as a top-down map.
- `actions`: every action the environment accepts, with its limits, taken from the environment's code. For VM tasks, list the world tools here. The page shows the shared shell, image viewer and VM limits separately.
- `turns`: how many actions per look and in total.
- `accepted` (optional): for a task scored against a fixed answer set, the answers that score in each round (`title`, `columns`, `rounds`). Longword's come from `worlds.longword.longest(rule, keys)` for the 24 rounds in `worlds/bench/extra.py`.

Update the entry whenever an environment's prompt, actions or limits change.
