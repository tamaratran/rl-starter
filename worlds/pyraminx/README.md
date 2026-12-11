# Pyraminx

Twist the tetrahedron until each of its four triangular faces has one color. The left camera shows the unfolded map the agent sees. The right camera shows the same twists on the solid puzzle. [Play the standalone preview](https://pyraminx--9s9g4eve.preview.devinapps.com/)

![A trained agent solves a Pyraminx in three twists](preview.gif)

## Play or record a run

Run either command from this folder. The first starts the player on port 8176. The second runs the trained agent and renders its actions directly from a fresh simulator replay to an MP4.

```sh
uv run --frozen --extra players uvicorn worlds.pyraminx.server:app --port 8176
uv run --frozen --extra players python -m worlds.headless --env pyraminx --output win
```

## Agent controls

Import `worlds` and create `gymnasium.make("Whim/Pyraminx-v0")`. Reset with a seed and `options={"depth": 3}` to scramble with one to three twists. The first twist always turns a full vertex layer. Each subsequent twist uses a different vertex from the previous one.

The RGB observation includes all 36 facelets. The four vertices are U (up), L (left), R (right), and B (back). All three B labels on the net represent the same vertex. Uppercase turns the full layer, including the tip. Lowercase turns just the tip. Each action rotates 120° clockwise looking in from the named vertex. A prime reverses it. The 16 discrete actions follow this order.

```text
U U' L L' R R' B B' u u' l l' r r' b b'
```

A solved twist earns +1 and terminates. Each unsolved twist costs 0.02, and the tenth unsolved twist ends the episode. To give an agent the image over MCP, start the stdio server and call `observe()` and `turn(move)`.

```sh
uv run --frozen --extra agent-eval python -m worlds.pyraminx.mcp --seed 200000
```

## Training and evaluation

```sh
uv run --frozen --extra players python -m worlds.pyraminx.train --output training
```

The Q-learning policy samples the 36 sticker colors from the image and uses the known twist permutations to look one move ahead. It shares an action value across moves that leave the same number of misplaced tip and layer stickers. It learns those values from rewards over 4,000 episodes at depths one through three.

On 200 depth-three test seeds, the untrained table solved 1 and the frozen table solved 184. All 170 distinct test arrangements were excluded as training starts. Some appeared later in training trajectories. Of 35 test episodes whose starts never appeared anywhere in training, the policy solved 29. The demo at seed 200000 finishes in three moves, **R′ b l′**.

Claude Sonnet 4.6 also played seed 200000 from the image with the same ten-twist budget. Its ten layer turns left the puzzle scrambled. [Replayable model calls and verdict](../../evals/vision/pyraminx.json)
