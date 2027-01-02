# Whimsical RL

Eleven small simulated worlds behind one Gymnasium interface, with a benchmark that any model or agent harness can play. The simulator grades every attempt from its own state, so scores do not depend on who chose the actions.

![Score against cost per attempt](evals/bench/pareto.svg)

<!-- results -->
| Model | Score | Wins | Cost per attempt | On the frontier |
|---|---:|---:|---:|:---:|
| GPT-6.3 Astra | 90.6% | 58/66 | $0.520 | yes |
| Gemini Helium (Medium) via antigravity | 85.4% | 60/66 | n/a |  |
| Claude Fable 5.2 | 76.0% | 56/66 | $0.327 | yes |
<!-- /results -->

Score is the win rate averaged over eight environments, each counted equally. Cost is the mean list-price spend per attempt. A model is on the frontier when no other model is both cheaper and better. Each model plays the same 66 attempts once, with one image, one reply of up to 16,384 tokens and no retries. [How the benchmark works](evals/bench/).

**Website.** `index.html` at the repository root shows the chart, the per-environment results and a preview of every environment. Open it locally with `python -m http.server` from the repository root, or publish it with GitHub Pages from the `main` branch root.

The Whimsical Bench site at [whimsicalbench.com](https://whimsicalbench.com) is the app in `site/`: `cd site && npm install && npm run dev`.

## Quick start

Use Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/tamaratran/rl-starter && cd rl-starter
uv run python -m worlds Whim/Marble-v0 --seed 7                     # play one episode
uv run --frozen --extra bench python -m worlds.bench --list         # list all envs and harnesses
uv run --frozen --extra bench python -m worlds.bench --smoke        # offline harness sanity check
uv run --frozen --all-extras --with pytest pytest -q                # run the tests
```

## Run any model or harness

One command runs any model or harness across both the core and extra environments. Name each target as `provider:name`:

| Provider / harness | Example | Needs |
|---|---|---|
| Anthropic API | `anthropic:claude-sonnet-5-5` | `ANTHROPIC_API_KEY` |
| OpenAI API | `openai:gpt-6.3-astra` | `OPENAI_API_KEY` |
| OpenRouter | `openrouter:google/gemini-2.5-pro` | `OPENROUTER_API_KEY` |
| Google Gemini | `gemini:gemini-2.5-pro` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) |
| Local Ollama | `ollama:qwen2.5vl` | `OLLAMA_HOST` (default `localhost:11434`) |
| Any OpenAI-compatible server (vLLM, LiteLLM, LM Studio) | `chat:my-model` | `BENCH_CHAT_URL` (or `OPENAI_BASE_URL`), optional `BENCH_CHAT_KEY` |
| Claude Code CLI harness | `claude-code:claude-sonnet-5-5` | `claude` on `PATH` |
| Codex CLI harness | `codex:gpt-6.3-astra` | `codex` on `PATH` |
| Any custom program or agent | `"command:python examples/harness.py"` | nothing |

```sh
# Check which API keys and CLI harnesses are ready on this machine
uv run --frozen --extra bench python -m worlds.bench --check

# Compare models and harnesses on any mix of core + extra environments
uv run --frozen --extra bench python -m worlds.bench \
  anthropic:claude-sonnet-5-5 claude-code:claude-sonnet-5-5 codex:gpt-6.3-astra \
  --env marble,maze --limit 2

# Run the full core suite, extra suite, or everything
uv run --frozen --extra bench python -m worlds.bench openrouter:google/gemini-2.5-pro --suite core
uv run --frozen --extra bench python -m worlds.bench gemini:gemini-2.5-pro --suite all --limit 1

# Bypass the reply cache while iterating on a harness
uv run --frozen --extra bench python -m worlds.bench "command:python examples/harness.py" --env marble --no-cache

# Rebuild the table, chart and website from evals/bench/
uv run --frozen --extra bench python -m worlds.bench.site
```

You can also invoke the core and extra runners directly (`python -m worlds.bench.run` and `python -m worlds.bench.extra`), or use the `worlds-bench` script entry point.

**Bring your own harness.** A `command:` model is any executable. It receives `{"prompt", "image", "images", "schema", "max_tokens"}` as JSON on stdin, where `image` is the first PNG path (`None` for text-only tasks), `images` lists every PNG path in order, and `schema` is the JSON Schema of the plan. Print the plan as JSON on the last line of stdout (optionally include `"_usage": {"input_tokens": ..., "output_tokens": ...}` to record token usage). Wrap an agent CLI, a multi-step loop or a local model this way; [examples/harness.py](examples/harness.py) is a minimal template.

**Results are files.** Each run writes `evals/bench/<model>.jsonl` with one graded attempt per line: actions, verdict, tokens and cost. Replies are saved by exact request, so rerunning the same command regrades every attempt in a fresh simulator without an API key. Add a model's list price to [worlds/bench/prices.json](worlds/bench/prices.json) to place it on the chart.

**Watch what each model did.** `python -m worlds.bench.replays` replays the saved actions of the first seed of every task variant into a video and checks the replayed grade against the saved one. [108 videos, six models on 18 variants](evals/bench/replays/).

**Maze, Keysound, Poker Showdown, Dockyard3D, Concert3D, Rubik, Grocery3D, Store, HotelRoom, Labyrinth, Spacewalk3D, Cups, EyeRead, PenRead, LipRead, VoiceLie, Chess Retro and Proof Game** need text alone, many pictures or many turns, so they run separately with `python -m worlds.bench.extra`. [The models on those eighteen](evals/extra/).

**Use the environments directly.** Every world is a plain `gym.Env`, so an RL library or a per-step agent can skip the benchmark entirely:

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Dockyard-v0")
image, info = env.reset(seed=7, options={"case": "angle"})
image, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

For agents that act step by step through tools, see [Evaluate an agent through MCP](#evaluate-an-agent-through-mcp). For a trainable controller that routes work to frozen models, see the [suite experiment](evals/orchestration-suite/).

## Browse the environments

See [environment categories and tool rules](AGENTS.md#environment-categories) for the interactive 3D worlds, predictive media tasks and digital puzzles and simulations.

Open an environment folder to see its animated preview and run it independently. [Watch the nine-environment video tour](media/environment-tour.mp4).

| Environment folder | What happens in the preview |
|---|---|
| [Dockyard](truckpark/) | Reverse a tractor-trailer into the receiving bay. |
| [Dockyard 3D](worlds/dockyard3d/) | Reverse a tractor-trailer into the receiving bay from the driver's seat using the side mirrors. |
| [Concert 3D](worlds/concert3d/) | Find a friend by their clothes in a hall of 600 people, from eye level. |
| [Rubik](worlds/rubik/) | Solve a fully scrambled 3x3x3 or 4x4x4 cube, or a 21x21x21, from two pictures of it. |
| [Mirror](worlds/mirror/) | Solve a one-colour Mirror cube by shape from two photographs of it. |
| [Bags](worlds/bags/) | Tell which of two real designer handbags, filmed side by side, is the counterfeit. |
| [Grocery 3D](worlds/grocery3d/) | Pick the fastest checkout lane from the shop floor by reading the signs and the queues. |
| [Hotel Room](worlds/hotelroom/) | Pack your own things from four cluttered walls of a hotel room and leave the look-alikes. |
| [Earthquake](worlds/earthquake/) | Pack up in an office; the floor may start to shake, and the hidden grade is whether you get under the desk. |
| [Labyrinth](worlds/labyrinth/) | Tilt a wooden board to roll a marble through a maze, past the holes, into the goal. |
| [Labyrinth Line](worlds/labyrinth/#follow-the-line-whimlabyrinthline-v0) | Tilt the board to roll a marble that keeps its speed along a painted line, past the holes beside it. |
| [Spacewalk3D](worlds/spacewalk3d/) | From inside the helmet, find the failed panel on a space station, repair it and get back to the airlock on limited oxygen. |
| [Store](worlds/store/) | Buy the cheapest item that fits a brief from a web shop with 24 listings, sizes, reviews and delivery rules, seen as screenshots. |
| [Grocery checkout](worlds/grocery/) | Identify eligible lines and join the fastest. |
| [Hotel checkout](worlds/hotel/) | Pack the guest gifts and any pantry items included in your stay. |
| [Cameraman](worlds/cameraman/) | Film the dancers to match the original six shots. |
| [Shop](worlds/shop/) | Buy the cheapest kettle that arrives on time. |
| [Marble](worlds/marble/) | Settle a marble on the target. |
| [Spacewalk](worlds/spacewalk/) | Repair a station panel and return to the airlock before oxygen runs out. |
| [Keysound](worlds/keysound/) | Name the keys typed from a recording of the keyboard. |
| [Backwards](worlds/backwards/) | Write Python code in reverse. |
| [Maze](worlds/maze/) | Find a path through a maze drawn in 400,000 ASCII characters. |
| [Cups](worlds/cups/) | Follow the ball while two hands slide up to seven cups around a table, hiding cups behind hands and each other. |
| [EyeRead](worlds/eyeread/) | Tell which page of a book someone is reading from a webcam clip of their eyes. |
| [PenRead](worlds/penread/) | Name the word a hand wrote from a silent clip of the pen moving; the pen leaves no ink. |
| [LipRead](worlds/lipread/) | Read an animal's lips: pick the sentence it said from a silent clip. |
| [LipReadNASA](worlds/lipnasa/) | Read a real speaker's lips: pick or write the phrase he said from a silent close-up of a NASA news conference. |
| [VoiceLie](worlds/voicelie/) | Find the caller who changed their story by telling which anonymous calls share a voice. |
| [Chess Retro](worlds/retro/) | Work out the game that led to a chess position, from a picture of the board. |
| [Proof Game](worlds/proofgame/) | Find the only game that reaches a chess position in the stated number of moves, from a picture of the board. |
| [Last Alarm](worlds/alarm/) | Wake to a weather alarm on a screen where every page people wrote stopped years ago. |
| [Cottage Bowl](worlds/cottagebowl/) | Cook, rest, prep and layer a hot-and-cold cottage cheese bowl without curdling or burning it. |
| [Cottage Bowl Real](worlds/cottagebowl/#real-footage-whimcottagebowlreal-v0) | Put shuffled stills from a real cottage cheese bowl video back in the order they were cooked. |
| [Pandemic](worlds/pandemic/) | Coordinate a Medic and Scientist across a 20-city world map to cure all 4 diseases before outbreaks or decks run out. |
| [Variant Sudoku](worlds/sudoku/) | Solve a sparse 9×9 Sudoku with Anti-Knight, Killer Cages, Thermometers, and Kropki Dots from the board image. |
| [Sudoku 1000](worlds/sudoku1000/) | Fill blank cells in two boxes of a 1000x1000 sudoku, given as text the boxes, rows and columns; the cells only come out together. |
| [Old Record](worlds/record/) | Name the song on one side of an old 78 rpm record, given as a sound file in a VM. |
| [Vinyl](worlds/vinyl/) | Name the notes of a slow tune from one close-up photo of the record's groove, by measuring its waves. |
| [Longword](worlds/longword/) | Find the longest word a keyboard rule allows: one hand, the top row, or changing hands on every letter. Most keyboards are shuffled. |
| [One Hand](worlds/onehand/) | Write a Python program using only the letters on the left half of the keyboard and no digits, so no `print`, `for`, `if`, `in` or `return`, and without running code from a string. |
| [Timed Reply](worlds/timedreply/) | Reply so that the whole request takes exactly 25 seconds. The reply itself is timed and can say anything. |
| [Telephone](worlds/codetalk/) | Make up a secret code in 60 seconds that a friend can read from your note and a stranger, told what 2 of 8 messages mean, cannot crack. |
| [Geoguesser](worlds/geoguesser/) | Name the country from one photo taken inside a real family's home: a living room, a kitchen or a bedroom. |
| [Weigh](worlds/weigh/) | Guess the weight in grams of the food on a real cafeteria plate from one overhead photo. |
| [Poker Showdown](worlds/poker/) | Predict the showdown winner of a poker broadcast with hole cards hidden. |

Spacewalk also includes a reward-trained flight rule policy and paired flights where Claude chooses each control from the suit display. [Train and replay the Spacewalk agent](worlds/spacewalk/#train-flight-rules-from-a-failed-vision-agent-run)

## Test every environment with a vision agent

Set `ANTHROPIC_API_KEY` and run:

```sh
uv run --frozen --extra players --extra vision python -m worlds.vision_eval --output agent-runs
```

Each episode starts with a fresh model context. On every turn Claude sees the task, its prior controls and notes, and a PNG of the current observation. Shop and Marble render their structured observations as images. The model picks one tool call at a time. Each environment saves its starting and ending images, model calls, executed Gymnasium actions and independently replayed verdict. Use `--env spacewalk` for a single flight or `--seed` for a different start. [See the eight recorded agent tests and replay instructions](evals/vision/).

## Replay the built-in policies

Dockyard also has a [trainable controller and frozen API worker experiment](evals/orchestration/). The controller can assign Astra or Fable, test the proposed maneuver in a simulator copy, and request a revision. The same parking verifier grades all policies.

The [suite experiment](evals/orchestration-suite/) trains that controller on all eight environments. It compares seven strategies on 45 matched starts with independent simulator grades and a separate replay video for each of the 15 variants.

Run the policies from the repo root. Each action goes directly to Gymnasium. A second environment starts from the same seed, executes the saved actions and supplies both the grade and the state for the MP4. Two spectator views share a widescreen frame with the policy, playback time and final score at its edges.

```sh
uv run --frozen --extra players python -m worlds.headless --output wins
```

The seven default policies use saved parameters learned from simulator rewards. Dockyard learns speed and braking on straight approaches. Hotel, Spacewalk and Shop use Q-learning. Grocery learns a one-step checkout decision. Marble fits a tilt-and-brake controller from episode returns. Cameraman learns six settings per named stage setup from framing feedback and the terminal bonus.

### Train a policy and film it

For example, Shop starts with equal action values. Selecting or quoting an offer pays zero immediately. Finishing with the correct outcome pays one. The learner visits its recorded transitions in reverse order, so later rewards can change the value of earlier selections. [Shop training loop](worlds/shop/train.py)

```sh
uv run --frozen --extra players python -m worlds.train_policies --env shop --output practice
uv run --frozen --extra players python -m worlds.headless --env shop --seed 700000 --untrained --output before
uv run --frozen --extra players python -m worlds.headless --env shop --seed 700000 --weights practice/shop/weights.npy --output after
```

The losing baseline command writes its movie and trace and exits with status 1. The final command plays the checkpoint produced by the first. Omit `--env` in the training command to train all four policies below with the same training RNG seed (7).

| Policy | Parameters learned from practice | Wins before → after on fresh seeds |
|---|---|---|
| [Shop](worlds/shop/train.py) | Q-values for six actions on a rendered receipt | 22 → 150 of 150 across compare, buy and cancel |
| [Grocery](worlds/grocery/train.py) | Action values for a subset of lane-sign types and a wait rank | 2 → 100 of 100 across two baskets |
| [Marble](worlds/marble/train.py) | Three control weights, fitted by cross-entropy search on discounted parking reward | 4 → 50 of 50 |
| [Cameraman](worlds/cameraman/train.py) | Pan, tilt and zoom for each cut, fitted by paired perturbations on practice takes | 0 → 100 of 100 across two fixed setups |

The test range starts at seed 700000 with 50 seeds per variant. Grocery shuffles the same lane types. Cameraman takes the named setup and identifies the cut from the reference image. The seed changes the opening camera position. Both stage layouts and the choreography appear during training. Shop and Marble convert their public structured observations into small RGB images for these policies. The two-camera movies use spectator renderings.

To evaluate all eight environments on a second set of seeds, run the benchmark. It saves every before/after action sequence and its independent replay grade, including losses. [Results by variant](evals/trained/report.json)

```sh
uv run --frozen --extra players python -m worlds.benchmark --output benchmark
```

Each run writes one MP4 and one JSON action log per environment. Use a new output directory each time. Select one policy with `--env concert`, change its starting floor with `--seed`, or use `--no-video` for scores only. For example, replay a saved episode with:

```sh
uv run --frozen --extra players python -m worlds.headless --replay wins/concert.json --output replay
```

The replay computes a fresh verdict from the actions. The command exits with status 1 if any episode scores zero, including incomplete episodes. Losing runs also retain their traces and visualizations.

## Run it

Use Python 3.10+ and uv.

```sh
uv run python -m worlds Whim/Shop-v0 --task buy --seed 7
uv run python -m worlds Whim/Shop-v0 --task compare --seed 7
uv run python -m worlds Whim/Marble-v0 --seed 7
uv run python -m worlds Whim/Marble-v0 --policy random --seed 7
uv run python -m unittest discover -s tests
```

With pip, install the project into a virtual environment with `python -m pip install -e .`, then run the Python commands above without `uv run`.

## Park a truck in Dockyard

From the repository root, start the simulator with one command:

```sh
uv run --extra dockyard dockyard
```

Open http://127.0.0.1:8000 and press **Play** to watch Claude Sonnet 4.6 reverse a tractor-trailer. The overhead view and bay close-up show the same drive call. Try **Angled approach** to watch the failed attempt. Open **Controls** for manual driving, driver selection, reset, and the tool-call history. The two recorded model runs and the scripted reference drivers play locally without an API key.

Each `drive(steer_deg, speed_mps, seconds)` call advances the simulator and returns an RGB frame. Negative speed reverses and zero brakes. A clean park requires reversing into the bay, aligning the trailer rear, and holding still for one second without a collision. The verifier checks both vehicle bodies throughout each maneuver.

To use it as a Gymnasium environment, import `worlds` and create `gym.make("Whim/Dockyard-v0")`. Set `options={"case": "straight"}`, `"angle"`, or `"pullup"` at reset. To run a **new** vision-model attempt, set `ANTHROPIC_API_KEY` in your environment:

```sh
uv run --extra dockyard --extra vision python -m truckpark.agent --case angle --seed 42 --output attempt.json
uv run --extra dockyard python -m truckpark.grade attempt.json
```

### Evaluate an agent through MCP

The visual driving eval runs a whole agent against a fresh simulator with two MCP tools. `observe()` returns the initial PNG and `drive(...)` returns the next PNG. The simulator owns the clock and records the actions. Parking, collision, a simulator limit, or the configured drive budget ends the attempt. The terminal image includes a short end-of-episode message.

With Claude Code 2.1.248 or later on PATH and `ANTHROPIC_API_KEY` set, run:

```sh
uv run --extra agent-eval python evals/dockyard/run_claude_code.py --model claude-sonnet-4-6 --output claude-attempt.json
```

The launcher reads the prompt, case, seed, drive budget, MCP tools and Claude Code built-ins from `evals/dockyard/visual.json`. For this profile it starts Claude Code in a fresh directory with built-in tools disabled and only Dockyard configured as an MCP server. Each trace records the task settings, harness version, model and executed drives. The launcher replays the trace and prints the independent grade.

**Other MCP clients, including Codex**, can launch the same server over stdio. Install it once from the repository with `uv sync --extra agent-eval`. For example, a Codex configuration can point to this interpreter and a fresh host-side output path:

```toml
[mcp_servers.dockyard]
command = "/absolute/path/to/rl-starter/.venv/bin/python"
args = ["-m", "truckpark.mcp_eval", "--task", "/absolute/path/to/rl-starter/evals/dockyard/visual.json", "--output", "/absolute/path/to/new-attempt.json", "--agent", "codex-cli-VERSION", "--model", "MODEL-ID"]
enabled_tools = ["observe", "drive"]
```

Give the Codex session the prompt from that same task file, select the named model, and independently grade its trace with `uv run --extra agent-eval python -m truckpark.grade /absolute/path/to/new-attempt.json`. The MCP allowlist controls that server's tools. For comparable image-only scores, the harness owner must also restrict the client's other tools and isolate the agent from the simulator source, reference actions and trace. The supplied Claude Code launcher configures the visual profile automatically. The Codex example configures the MCP connection only.

To run all tests, use `uv run --extra dockyard --extra agent-eval --with pytest --with httpx python -m pytest -q`.

### Practice across attempts

Run either visual agent eval with Claude Code and `ANTHROPIC_API_KEY`. Choose a new output directory each time.

```sh
uv run --extra agent-eval python -m worlds.practice --plan evals/dockyard/practice.json --model claude-sonnet-4-6 --output-dir parking-run
uv run --extra agent-eval python -m worlds.practice --plan evals/grocery/practice.json --model claude-sonnet-4-6 --output-dir grocery-run
```

The runner resets to the same practice start for up to three attempts, stopping practice at the first verified success. After each practice attempt it replays the recorded actions and gives the same agent its final image, actions, and verdict. The agent writes a short note. Each subsequent episode starts in a fresh session with the original prompt and accumulated notes. This tests adaptation through notes with fixed model weights.

One held-out attempt follows, even if practice never succeeds. Dockyard changes from a straight to an angled approach. Grocery changes the basket, payment method, and lane layout. The driving or shopping agent receives images via MCP and has no built-in tools in these profiles. The plan's `practice_attempts` and `held_out` fields set the budget and test start.

Open `report.json` in the output directory for the first-try, within-budget, and held-out scores. Each trial directory contains the action trace, final PNG, and independently replayed verdict. Practice results also contain the note passed forward.

The Claude Code launcher allows 15 minutes of wall time per episode. If that expires after the MCP server starts, the runner grades the actions already recorded and marks the verdict with `agent_timeout_seconds`.

### Grocery checkout

In `Whim/GroceryCheckout-v0`, the shopper sees a basket size, a payment method, and five signs. The agent calls `observe()`, then submits `checkout(eligible_lanes, join_lane)`. It earns 1 point for naming **every** open lane that accepts the basket and payment, and joining the one with the shortest posted wait. A valid submission ends the episode.

For example, 12 items and cash rule out a 10-item express lane and a card-only self-checkout. At the default practice start, lanes 1 and 4 accept the shopper. Their waits are 1 and 6 minutes, so `checkout([1, 4], 1)` earns 1 point. Lane numbers and waits depend on the seed.

## Shop and Marble

**Shop** is a simulated store with two kettle offers, a selection, a quote, and one order slot. Selecting a kettle and ordering it are separate actions. The observation includes prices, delivery times, order state, and the assigned task ID. Set the task at reset or let the environment sample one. Finish submits the result for grading.

| Task | Outcome that earns +1 |
| --- | --- |
| Compare | Quote the lowest price without changing an order during the episode. |
| Buy | Place an order arriving within two days at the cheapest eligible price. |
| Cancel | Remove the pending order present at reset. |

**Marble** simulates a tilting track with three controls. The observation contains position, speed, star position, and consecutive settled steps. The marble earns +1 after five consecutive steps near the star at low speed. Reaching the track edge ends the episode with zero reward.

Both examples return scalar rewards for training and named checks in `info["objectives"]` at a task ending. At an external step limit the runner reports truncation. The included baselines are hand-written players.

## Use from Python

```python
import gymnasium as gym
import worlds
from worlds.runner import run_episode
from worlds.shop import Task, shop_policy

env = gym.make("Whim/Shop-v0")
try:
    episode = run_episode(env, shop_policy, seed=7, options={"task": Task.BUY})
    print(episode.objectives)
finally:
    env.close()
```

## Add a world or a task

1. For a new task on an existing world, define the starting setup, expose the goal to the player, and grade the outcome. Decide which objectives are required for success. The shop checks purchase, delivery and price separately before awarding its single reward.
2. For a new world, implement `gym.Env`, declare its action and observation spaces, and implement `reset(seed=..., options=...)` and `step(action)`. Use the environment's seeded RNG for scenario generation. Register an ID and step limit in `worlds/__init__.py`.
3. Pass the environment and any compatible policy to `run_episode`. To include it in the example CLI, add a reference player to `BASELINES`. Validate the spaces with Gymnasium's `check_env` and exercise both winning and losing runs.

For a hardware world, the same methods can send bounded commands and read timestamped sensors. Reset would bring the apparatus to a verified starting state. Hardware timing, an independent stop mechanism, and fault handling belong in that world's implementation. The included marble environment runs entirely in software.
