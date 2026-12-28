# Cottage Bowl 3D

Cook a ticket of two hot-and-cold cottage cheese bowls in a kitchen you walk round. The kitchen is a square 3D room, three steps across each way, and the cook stands at one of its nine places facing one of its four walls: a stove with one pan, a heat knob, a sink and a waste bin; a counter with two bowls on mats and a chopping board; open shelves holding all fifteen ingredients; and the pass with a bell. The two-bowl benchmark draws the room with the same Three.js renderer, lighting and materials as the website walk-through. The cupboards, fridge, window and door are scenery. [Cottage Bowl](../cottagebowl/) was a flat drawing with a menu of fifteen named moves; here there is no menu, only where you walk, where you look and what you click.

![The reference cook making both bowls](preview.gif)

## Use with Gymnasium

For the benchmark pictures, install Node.js and Google Chrome and run `npm ci --prefix site` from the repository root. The first observation starts a headless browser using local assets and software rendering. Omit `walkthrough=True` for the original Python renderer used by historical runs and the larger kitchen.

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/CottageBowl3D-v0", walkthrough=True)
picture, info = env.reset(
    seed=0
)  # info["brief"]: "Bowl 1: lean cottage cheese, then bacon cooked brown, ..."
picture, reward, done, _, info = env.step((6, 480, 300))  # (move, x, y)
```

- **Picture:** 960x640. The kitchen from where you stand, and what is in your hand along the bottom.
- **Moves:** 0 turn left, 1 turn right, 2 step forward, 3 step back, 4 step left, 5 step right, 6 use the thing at (x, y), 7 wait. Turning is on the spot and a step never turns you; a wall stops a step. 200 moves at most, which leaves the reference cook's 110 to 120 about 80 to spare for looking round and redoing things.
- **Reach:** `use` only touches things on the wall you face, and only from the row of places right up against it (`info["within_reach"]`). From further back you see more of the room but can touch nothing.
- **Using things:** a thing on the shelves gives a portion. The pan, the board and a bowl take what you hold, or give what they hold to an empty hand; the board chops first. A mat gives up or takes back its bowl. The sink drains a bowl you hold, the bin empties your hand, the knob turns one step up (click right of its middle) or down (left), and the bell serves.
- **Anything goes anywhere:** any ingredient can go in the pan, on the board or in either bowl, so most of what can be done is wrong.
- **Time:** every move, walking and turning included, is one tick. The pan heats toward its flame (off, low, medium, high) and cools when it is turned down; food in it keeps cooking; food in your hand cools.
- **What shows:** food goes raw, pale, golden, brown with dark stripes, then black and smoking. White steam is warm, red waves and sparks are scalding. Watery cottage cheese leaves a yellow puddle round it in the bowl. No thing in the kitchen is labelled and no temperature or timer is shown; the only words in the picture are the "In your hand" caption.
- **A bowl is right** when it holds, bottom up, the ticket's cottage cheese (drained), its cooked thing at the asked colour and put in warm, its fresh thing chopped, and its finish, and stands on its own mat.
- **Verdict:** `both bowls right`, what is wrong with each bowl, or `never rang the bell`.

**Larger kitchen:** `gym.make("Whim/CottageBowl3D-v0", **worlds.cottagebowl3d.LARGE)` is five steps across each way (25 places), with a second pan and its own knob further along the stove wall, a ticket of four bowls on four mats, and 400 moves. Each wall is wider than one look shows, so the far pan and mats 3 and 4 only come into view after stepping along the wall. The walk from stove to mats is longer, and food taken off a low flame goes cold before it arrives; the reference cook cooks on medium and lets it cool to warm on the way, using one pan and about 340 moves. The benchmark runs it as the `4 bowls` variant; saved shifts carry `size`, so `replay(seed, actions, **size)`, the film and the run viewer rebuild the same kitchen. The agent task still uses the small kitchen. [Larger benchmark results](../../evals/larger/README.md)

`worlds.cottagebowl3d.replay(seed, actions)` regrades any saved shift. `solve(env)` is the reference cook, who knows the ticket and which tub is watery; it takes 110 to 120 moves, one bowl after the other, walking to the middle of each wall it needs.

## Film a model's attempt

```sh
uv run --frozen --all-extras python -m worlds.cottagebowl3d.film evals/cottagebowl3d/command-codex-gpt-6.3-astra.jsonl out/ --name "GPT-6.3 Astra"
```

## Benchmark

`python -m worlds.bench <model> --env cottagebowl3d` plays six two-bowl and six four-bowl kitchens. The model gets the rules, the ticket, its own moves so far and the current picture, has no tools, and answers one move per call.

Run this command to rebuild the two-bowl replays and the three seed 5 clips from the saved inputs.

```sh
python -m worlds.cottagebowl3d.replay site/public/rl/replays/cottagebowl3d evals/cottagebowl3d --model-clips site/public/rl/models/cottagebowl3d
```

## Agent task

`python -m worlds.agent run worlds.cottagebowl3d.agent <model> --round 0` (rounds 0 to 5 are the benchmark's six kitchens) gives Codex a shell in a VM with no internet and two tools on the kitchen, which runs outside the VM: `see()` shows it as it stands and `move(move, x, y)` makes one real move. It is one shift with the same 200 moves and no undo, and the agent is told the same rules and ticket as the benchmark. Its moves are written to `shift.json` with a receipt after each one, and that file is graded by playing them again. See [agent.py](agent.py).
