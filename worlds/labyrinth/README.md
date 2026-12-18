# Labyrinth

Roll a steel marble through a tilting wooden labyrinth, past nine holes, into the goal. The board is an 8x6 maze seen from the player's seat, and it leans in the picture as you tilt it. [Marble](../marble/) rolled along a single line with no walls.

![The reference player rolling the marble to the goal](preview.gif)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Labyrinth-v0")
picture, info = env.reset(seed=0)
picture, reward, done, _, info = env.step(
    (1.0, 0.0, 0.5)
)  # right side down for half a second
```

- **Picture:** 960x640. The marble starts in the blue ring; the goal is the hole with the green ring.
- **Action:** `(tilt right, tilt toward you, seconds)`. Tilts run from -1 to 1 and seconds from 0.1 to 2. The marble rolls downhill, keeps its speed between commands, and bounces a little off walls.
- **Clock:** 60 seconds of rolling.
- **Verdict:** `reached the goal`, `fell in a hole` or `ran out of time`.
- **Every board** has a route from start to goal that crosses no hole; three extra gaps in the walls give it more than one way round.

`worlds.labyrinth.replay(seed, actions)` regrades any saved run. `solve(env)` is the reference player, who knows the maze.

## Film a model's attempt

```sh
uv run --frozen --all-extras python -m worlds.labyrinth.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
```
