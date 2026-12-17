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
