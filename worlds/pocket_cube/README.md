# Pocket Cube

[Play the standalone puzzle](https://pocket-cube--1xboni08.preview.devinapps.com/). Turn the top, right or front layer until each of the six faces matches its color label and the star returns to the lower-right corner of the top face. **Watch trained agent** starts the learned policy from the same scramble. **Retry** restores it for manual play.

![Untrained and trained policies play the same cube](preview.gif)

Launch from this folder and open http://127.0.0.1:8175/.

```sh
uv run --frozen --extra players uvicorn worlds.pocket_cube.server:app --port 8175
```

## Environment

Import `worlds`, then call `gymnasium.make("Whim/PocketCube-v0")`. Reset with `seed` and `options={"depth": 3}` for one to three legal scrambling turns. Consecutive scrambling turns use different faces. Actions 0–5 are U, U′, R, R′, F, F′. Clockwise is viewed from outside the turned face. A prime reverses the quarter-turn. The opposite corner stays fixed.

The RGB observation shows the folded cube and a net of all 24 stickers. The simulator rotates both sticker positions and normals and checks the entire sticker array against the home arrangement. A solved cube terminates with reward +1. Each other turn costs 0.02 and the episode truncates after ten turns. Replay needs only the seed, scramble depth and actions.

For image-based agent interaction, run the following command as an MCP stdio server. Its tools are `observe()` and `turn(move)`.

```sh
uv run --frozen --extra agent-eval python -m worlds.pocket_cube.mcp --depth 3 --seed 200000
```

## Training

```sh
uv run --frozen --extra players python -m worlds.pocket_cube.train --output cube-run
```

Tabular Q-learning samples 24 sticker-center pixels, explores turns, and updates action values from Gymnasium rewards. The default 4,500 episodes cycle through depths 1, 2 and 3. The trainer writes its checkpoint and evaluates the frozen table and an untrained table on the same 200 three-turn scrambles (seeds 200000–200199). Independent replay checks each result.

Success rose from **2/200 to 200/200**. The test seeds produced 85 distinct starting arrangements, all encountered during training. This measures recall of shallow scrambles. On the recorded seed 200000 the trained policy solves the cube with R′ F R.
