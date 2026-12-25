# Spacewalk

Fly to the service panel, stop and latch to repair it, then stop and latch at the airlock. The suit starts with 32 oxygen ticks. Every action consumes one tick, and a successful final latch must leave at least one tick in reserve. Crossing the tether boundary trips the safety reel.

![A trained policy makes a repair and returns to the airlock](preview.gif)

The Gymnasium environment `Whim/Spacewalk-v0` returns a 136 × 108 RGB suit display. The pale circle marks the suit, the amber square marks the active target, and the compass shows drift. The seven controls are coast, left, right, up, down, brake and latch. A thrust changes velocity by one cell per tick along one axis. Each component is capped at one. Braking cancels both components. A latch while drifting uses a tick and the suit keeps moving.

## Run a flight

From the repo root, these commands render the trained policy, train a fresh Q-table, or launch an MCP server that returns the same display after each maneuver.

```sh
uv run --frozen --extra players python -m worlds.headless --env spacewalk --output flight
uv run --frozen --extra players python -m worlds.spacewalk.train --output training
uv run --frozen --extra agent-eval python -m worlds.spacewalk.mcp --seed 200000
```

Training samples actions and updates a Q-table from distance progress, repair, return and failure rewards. The policy reads the suit, target and compass from pixels. Test seeds 200000–200099 define 93 distinct airlock/panel pairs. Training excludes all 93 pairs. Across the 100 test episodes, the untrained policy won zero and the policy trained for 5,000 episodes won all 100. The preview shows seed 200000, a successful 19-action round trip with 13 oxygen ticks left.

## Train flight rules from a failed vision-agent run

> **Recorded under earlier rules.** The results and saved files in this section were recorded before Spacewalk gained truss obstacles, speed-2 momentum and an N2 propellant limit (commit `8fc0c86d`). The current simulator no longer reproduces them, so they are kept as history and are not regraded by the tests. To replay them, check out the commit before that change (`git checkout 8fc0c86d~1`).

The starting policy copies Claude's most frequent action for each combination of target direction and drift in its first failed flight. It coasts in states it has never seen. Claude then proposes ordered flight rules. Each proposal flies 12 practice layouts and receives the number of safe returns, average reward and an example failed trajectory. A final search tries changing a single action in a state visited during a failed practice flight. It keeps changes that improve the number of wins, breaking ties by average reward.

On the final 100 distinct layouts, the copied policy won **0**, the best Claude proposal won **44**, and three reward-selected action changes raised that to **96**. The two 100-layout test sets and the 12 practice layouts have no airlock/panel pairs in common. Each action in these tests was chosen by Python applying the frozen rules to four features decoded from the RGB image. Claude's weights stayed fixed.

Reproduce the full rule search using recorded model submissions and fresh simulator rewards:

```sh
uv run --frozen --extra players --extra vision python -m worlds.spacewalk.policy_search \
  --source evals/vision/spacewalk.json --proposals evals/spacewalk/training/practice.json \
  --output reproduced-training
```

To request fresh proposals from Claude, set `ANTHROPIC_API_KEY` and replace `--proposals evals/spacewalk/training/practice.json` with `--rounds 9`. To let Claude choose every action from the image using the frozen instructions, run:

```sh
uv run --frozen --extra players --extra vision python -m worlds.vision_eval \
  --env spacewalk --seed 880000 --spacewalk-instruments \
  --spacewalk-policy evals/spacewalk/training/refined.json --output live-flight
```

Omit `--spacewalk-policy` to run the same display and controls without learned instructions. Omit `--spacewalk-instruments` to use the original suit image. The optional instrument labels show the sign of the target offset and the drift on each axis, decoded from the existing pixels. [Live results and replay commands](../../evals/spacewalk/).
