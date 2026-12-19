# Concert

A camera above a concert floor shows a lit crowd of people, not markers. You wear the teal hoodie at the back; a message on your phone says what your friend is wearing, and a few strangers share her cap or her jacket. Hurry across an empty spot in one second, walk in two, or let someone make room in three. Hurrying into a person knocks them down and ends the episode. People shuffle between spots while you move. Reaching the friend on the final second counts.

[Open the standalone player](https://concert-crowd--07kpn5j6.preview.devinapps.com/)

![Concert episode replay](preview.gif)

Launch from this folder with `uv` and open http://127.0.0.1:8174/.

```sh
uv run --frozen --extra players uvicorn worlds.concert.server:app --port 8174
```

## Train and evaluate

```sh
uv run --frozen --extra players python -m worlds.concert.train --output concert-run
```

**Watch trained agent** runs the bundled Q-table on the floor you select. During training, the agent samples actions, receives the next RGB frame and reward, and updates its values using one-step Q-learning with learning rate 0.12 and discount 0.95. Visual features encode distance to the friend, time remaining relative to distance, whether a move gets closer, the neighboring tile and pace. Walking and hurrying are available in all four directions. Intermediate steps cost 0.02 per simulated second. Meeting the friend earns +1 and a knockdown or timeout earns −1.

Training uses floor seeds 0–4999 and exploration RNG seed 7. Evaluation freezes the table, disables exploration, and replays each action sequence from its original seed. Both policies face the same 200 held-out floors, 200000–200199. The untrained table won 0. The trained table won **171**, timed out on 19 and knocked someone down on 10. The [training report](report.json) includes the success counts per 100 training episodes. Each new run writes its own report, checkpoint and first held-out trace into the output directory.

Gymnasium ID: `Whim/Concert-v0` after importing `worlds`. For an MCP client, run `uv run --frozen --extra agent-eval python -m worlds.concert.mcp --seed 42` over stdio. The agent sees the floor via `observe()` and moves via `move(direction, pace)`.
