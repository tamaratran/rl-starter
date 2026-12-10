# Whimsical RL

Build several worlds and play them through one Gymnasium interface. Each world defines what the player can observe and do. Each task defines what earns a reward.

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

Open http://127.0.0.1:8000 and press **Play** to watch Claude Sonnet 4.6 reverse a tractor-trailer using only the overhead images. Try **Angled approach** to watch its failed attempt, or use the steering and speed controls and press **Send drive call** to park it yourself. The two recorded model runs and the scripted reference drivers play locally without an API key.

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
