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

To run all tests, use `uv run --extra dockyard --with pytest --with httpx python -m pytest -q`.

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
