# Whimsical RL

Build several worlds and play them through one Gymnasium interface. Each world defines what the player can observe and do. Each task defines what earns a reward.

## Browse the environments

Open an environment folder to see its animated preview and run it independently. [Watch the nine-environment video tour](media/environment-tour.mp4).

| Environment folder | What happens in the preview |
|---|---|
| [Dockyard](truckpark/) | Reverse a tractor-trailer into the receiving bay. |
| [Grocery checkout](worlds/grocery/) | Identify eligible lines and join the fastest. |
| [Hotel checkout](worlds/hotel/) | Pack the guest gifts and any pantry items included in your stay. |
| [Cameraman](worlds/cameraman/) | Film the dancers to match the original six shots. |
| [Concert](worlds/concert/) | Meet a friend in the crowd before time runs out. |
| [Pocket Cube](worlds/pocket_cube/) | Restore six faces and bring a starred corner home in ten turns. |
| [Shop](worlds/shop/) | Buy the cheapest kettle that arrives on time. |
| [Marble](worlds/marble/) | Settle a marble on the target. |
| [Spacewalk](worlds/spacewalk/) | Repair a station panel and return to the airlock before oxygen runs out. |

Spacewalk also includes a reward-trained flight rule policy and paired flights where Claude chooses each control from the suit display. [Train and replay the Spacewalk agent](worlds/spacewalk/#train-flight-rules-from-a-failed-vision-agent-run)

## Test every environment with a vision agent

Set `ANTHROPIC_API_KEY` and run:

```sh
uv run --frozen --extra players --extra vision python -m worlds.vision_eval --output agent-runs
```

Each episode starts with a fresh model context. On every turn Claude sees the task, its prior controls and notes, and a PNG of the current observation. Shop and Marble render their structured observations as images. The model picks one tool call at a time. Each environment saves its starting and ending images, model calls, executed Gymnasium actions and independently replayed verdict. Use `--env spacewalk` for a single flight or `--seed` for a different start. [See the nine recorded agent tests and replay instructions](evals/vision/).

## Replay the built-in policies

Run the policies from the repo root. Each action goes directly to Gymnasium. A second environment starts from the same seed, executes the saved actions and supplies both the grade and the state for the MP4. Two spectator views share a widescreen frame with the policy, playback time and final score at its edges.

```sh
uv run --frozen --extra players python -m worlds.headless --output wins
```

Dockyard (straight approach), Concert, Pocket Cube, Hotel checkout and Spacewalk use trained Q-tables. Grocery reads the printed basket and lane signs from the image. Cameraman searches for six camera settings by filming practice takes and reading the simulator's framing-error feedback. Shop and Marble use their hand-written observation-based controllers.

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
