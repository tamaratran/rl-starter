# Cottage Bowl 3D

Cook a ticket of two hot-and-cold cottage cheese bowls in a kitchen you stand in. The kitchen is a 3D scene with four walls: a stove with one pan, a heat knob, a sink and a waste bin; a counter with two bowls on mats and a chopping board; open shelves holding all fifteen ingredients; and the pass with a bell. Every view is ray-traced as solids from where the cook stands. [Cottage Bowl](../cottagebowl/) was a flat drawing with a menu of fifteen named moves; here there is no menu, only where you look and what you click.

![The reference cook making both bowls](preview.gif)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/CottageBowl3D-v0")
picture, info = env.reset(
    seed=0
)  # info["brief"]: "Bowl 1: lean cottage cheese, then bacon cooked brown, ..."
picture, reward, done, _, info = env.step((2, 480, 300))  # (move, x, y)
```

- **Picture:** 960x640. The wall you face, and what is in your hand along the bottom.
- **Moves:** 0 look left, 1 look right, 2 use the thing at (x, y), 3 wait. 120 moves at most, which leaves the reference cook's 70 about 50 to spare for looking round and redoing things.
- **Using things:** a thing on the shelves gives a portion. The pan, the board and a bowl take what you hold, or give what they hold to an empty hand; the board chops first. A mat gives up or takes back its bowl. The sink drains a bowl you hold, the bin empties your hand, the knob turns one step up (click right of its middle) or down (left), and the bell serves.
- **Anything goes anywhere:** any ingredient can go in the pan, on the board or in either bowl, so most of what can be done is wrong.
- **Time:** every move, looking round included, is one tick. The pan heats toward its flame (off, low, medium, high) and cools when it is turned down; food in it keeps cooking; food in your hand cools.
- **What shows:** food goes raw, pale, golden, brown with dark stripes, then black and smoking. White steam is warm, red waves and sparks are scalding. Watery cottage cheese leaves a yellow puddle round it in the bowl. No thing in the kitchen is labelled and no temperature or timer is shown; the only words in the picture are the "In your hand" and "Wall 3 of 4" captions.
- **A bowl is right** when it holds, bottom up, the ticket's cottage cheese (drained), its cooked thing at the asked colour and put in warm, its fresh thing chopped, and its finish, and stands on its own mat.
- **Verdict:** `both bowls right`, what is wrong with each bowl, or `never rang the bell`.

`worlds.cottagebowl3d.replay(seed, actions)` regrades any saved shift. `solve(env)` is the reference cook, who knows the ticket and which tub is watery; it takes about 70 moves, one bowl after the other.

## Film a model's attempt

```sh
uv run --frozen --all-extras python -m worlds.cottagebowl3d.film evals/codex/openai-gpt-6.3-astra.jsonl out/ --name "GPT-6.3 Astra"
```

## Benchmark

`python -m worlds.bench <model> --env cottagebowl3d` plays six kitchens. The model gets the rules, the ticket, its own moves so far and the current picture, has no tools, and answers one move per call. No model has been run on it yet.
