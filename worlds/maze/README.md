# Maze

Find a path through a maze drawn in 401,802 ASCII characters. The observation is the whole drawing as text: 501 lines of 801 characters, `#` for walls, spaces for floor, `S` and `G`. The agent submits one walk as letters (`U`, `D`, `L`, `R`), one character per step. The simulator follows it step by step: entering a wall fails, reaching `G` wins.

![The reference walker searches the maze and traces its walk](preview.gif)

Each seed draws a different maze with exactly one route between any two points and about 17,000 dead ends. `S` is placed at random and `G` at the point farthest from it, so the walk is several thousand steps long.

```python
env = gym.make("Whim/Maze-v0")
maze, info = env.reset(seed=1)
*_, verdict = env.step(walk)  # {"success", "reason", "steps", "stopped_at", "shortest"}
```

`gym.make("Whim/Maze-v0", rows=20, cols=30)` draws a smaller maze, up to 1,000 cells each way (about four million characters). `worlds.maze.solver.solve(maze)` is a reference walker that reads only the text. Redraw the preview with:

```sh
uv run --frozen --extra players python -m worlds.maze.preview
```

## Maze 3D

`Whim/Maze3D-v0` uses the same seeded layout, start and goal as the text maze at matching dimensions. The player starts facing an open passage. Each turn shows one 576×360 RGB view. Teal dots mark visited tiles. Entering the tile with the green pillar earns 1 and ends the walk. Every other action earns 0. Bumping a wall spends a move in place. Running out of moves truncates the episode.

```python
import gymnasium as gym
import worlds
from worlds.maze.first_person import ACTIONS

env = gym.make("Whim/Maze3D-v0", rows=4, cols=5)
frame, info = env.reset(seed=0)
frame, reward, won, timeout, info = env.step(ACTIONS.index("forward"))
```

The tools-off benchmark sends the view, rules, move history and blocked move numbers. Each reply chooses one move. `forward` and `back` move one tile while keeping the same heading. `left` and `right` turn 90° in place. An invalid reply ends the attempt with a zero. The runner saves the replies, actions and blocked moves alongside the verdict.

Run seeds 0–2 on each size with the subscription harnesses. The 4×5 and 5×6 layouts allow 80 and 120 actions respectively, including turns. Use `--env maze` for the separate one-shot text puzzle.

```sh
uv run --frozen --extra bench python -m worlds.bench \
  codex:gpt-6.3-astra claude-code:claude-fable-5-2 codex:gpt-6.1-terra --env maze3d
```
