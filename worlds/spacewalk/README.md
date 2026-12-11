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
