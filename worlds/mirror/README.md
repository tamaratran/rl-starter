# Mirror

Solve a Mirror cube from two photographs of it. It turns like a 3x3x3, but all 26 pieces carry the same silver foil and every one is a different size, so it is solved by shape: a smooth block when solved, a lumpy one when mixed.

![A Mirror cube mixed by 25 turns](preview.png)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Mirror-v0").unwrapped
picture, info = env.reset(seed=0)  # options={"depth": 6} for a shorter scramble
picture, reward, solved, late, info = env.play([info["moves"].index("R'")])
```

- **Picture:** 960x520, ray traced: foil that reflects the table, the room and the other pieces, black plastic rims, a soft shadow from the window. Left: top, front and right. Right: the same cube turned over, showing bottom, left and back. Drawing one takes a few seconds.
- **Action:** one turn, an index into `info["moves"]`: `U D L R F B`, each plain, with `'` or `2`. `step` takes one turn; `play` takes several and photographs once.
- **Verdict:** `solved` when it is the smooth block again, `turn limit` after 300 turns. `worlds.mirror.replay(seed, depth, actions)` regrades any attempt.

## One model so far

GPT-6.3 Astra through Codex on a ChatGPT plan: up to 60 turns a call, new photographs after each, at most 6 calls. Three scrambles a column. [How it was run](../../evals/codex/README.md).

| 2 turns | 6 turns | 25 turns |
|---:|---:|---:|
| 3/3 | 1/3 | 0/3 |
