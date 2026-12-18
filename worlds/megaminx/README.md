# Megaminx

Solve a Megaminx from four photographs of it: twelve five-sided faces, 132 stickers, mixed by 40 random turns.

![A Megaminx mixed by 40 turns](preview.png)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Megaminx-v0").unwrapped
picture, info = env.reset(seed=0)  # options={"depth": 6} for a shorter scramble
picture, reward, solved, late, info = env.play([info["moves"].index("green2'")])
```

- **Picture:** 1200x968, ray traced. Nothing is printed on the puzzle. Photographs 1 and 2 are taken from the front and from behind; for 3 and 4 it is rolled over toward the camera and photographed the same way. Together they show all twelve faces. Drawing one takes several seconds.
- **Action:** one turn, an index into `info["moves"]`. A face is named by the colour of its centre, which never moves: `white red green purple yellow blue sky orange lime pink brown grey`. Plain is a fifth of a turn clockwise seen face-on, `'` a fifth counter-clockwise, `2` and `2'` two fifths. 48 in all. `step` takes one turn; `play` takes several and photographs once.
- **Verdict:** `solved` when every face is one colour, `turn limit` after 300 turns. `worlds.megaminx.replay(seed, depth, actions)` regrades any attempt.

## One model so far

GPT-6.3 Astra through Codex on a ChatGPT plan: up to 60 turns a call, new photographs after each, at most 6 calls. Three scrambles a column. [How it was run](../../evals/codex/README.md).

| 2 turns | 6 turns | 40 turns |
|---:|---:|---:|
| 3/3 | 3/3 | 0/3 |
