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

**Larger board:** `gym.make("Whim/Labyrinth-v0", **worlds.labyrinth.LARGE)` is a 16x12 maze with 30 holes and a 180 second clock, seen from further back so it fills the same picture; the reference route is 35 to 61 cells long. The benchmark plays it as the `16x12 board` variant with up to 120 commands; saved runs carry `size`, so `replay(seed, actions, **size)` and the film rebuild the same board. [Larger benchmark results](../../evals/larger/README.md)

`worlds.labyrinth.replay(seed, actions)` regrades any saved run. `solve(env)` is the reference player, who knows the maze.

## Film a model's attempt

```sh
uv run --frozen --all-extras python -m worlds.labyrinth.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
```

## Follow the line: `Whim/LabyrinthLine-v0`

The maze above mostly tests finding a route: its holes are off the route and its walls catch the marble. This board is closer to the wooden toy. One painted line runs from the start ring to the goal, the holes sit right beside it, there are only a few walls, and the marble keeps its speed, so it has to be steered and braked.

![The reference player following the line](line.gif)

```python
env = gym.make("Whim/LabyrinthLine-v0", length="short")  # or "long"
picture, info = env.reset(seed=0)
picture, reward, done, _, info = env.step((0.3, 0.0, 0.3))
```

- **Picture:** 960x640, with the marble's last eight places, 0.1 seconds apart, drawn as pale dots so its speed and direction can be read from one still.
- **Action:** the same `(tilt right, tilt toward you, seconds)`.
- **Rolling:** a levelled board takes almost no speed off the marble; a second later it still has over 80% of it.
- **Score:** the share of the line the marble has followed when the round ends, in `info["progress"]` and paid once as the last reward. Line skipped by cutting across the board does not count.
- **Clock:** 45 seconds of rolling.
- **Verdict:** `reached the goal`, `fell in a hole`, `left the line for the goal` or `ran out of time`.
- **Boards:** `short` lines run through 9 squares and `long` ones through 15.

| Player, mean share of the line | Short | Long |
|---|---:|---:|
| Reference player, who knows the board | 100% | 100% |
| Random tilts, 40 commands | 18% | 11% |
| Tilting straight at the goal | 16% | 7% |

`worlds.labyrinth.line.replay(seed, actions, length)` regrades a saved run and `worlds.labyrinth.line.solve(env)` is the reference player. No model has been run on this board yet. The benchmark plays 12 short boards with up to 50 commands and 6 long boards with up to 80.
