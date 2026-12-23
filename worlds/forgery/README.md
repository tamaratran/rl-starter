# Forgery

An old master painting hangs above a forger's copy. Mark every place the copy differs.

![A Bruegel above a copy with three changes](preview.jpg)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Forgery-v0", changes=5, size="small").unwrapped
picture, info = env.reset(seed=0)
picture, reward, done, _, info = env.step([(480, 1010), (702, 1215)])
```

- **Picture:** 1060x1526, the original on top and the copy underneath, each a 900x640 canvas in a frame.
- **Changes:** `changes` round patches of the copy are repainted: recoloured, mirrored, enlarged, or painted over with what was beside them. `size` sets their radius in pixels: `large` 30 to 44, `small` 17 to 25, `tiny` 10 to 14. Every change alters its patch enough to see, and no two touch.
- **Not a change:** the copy is a shade different all over, slightly soft and grainy, so laying one picture over the other finds nothing.
- **Action:** a list of marks, each `(x, y)` in picture pixels, on either canvas. A mark counts for a change when it is within 12 pixels of the patch.
- **Verdict:** `found every change` only when every change has a mark and no mark is anywhere else. `info` gives `found` and `wrong`. `worlds.forgery.replay(seed, changes, size, marks)` regrades any attempt.

## The paintings

All nine are in the public domain; the files are cropped from Wikimedia Commons.

| File | Painting |
|---|---|
| `boating` | Pierre-Auguste Renoir, *Luncheon of the Boating Party*, 1881 |
| `carnival` | Pieter Bruegel the Elder, *The Fight Between Carnival and Lent*, 1559 |
| `census` | Pieter Bruegel the Elder, *The Census at Bethlehem*, 1566 |
| `gallery` | David Teniers the Younger, *Archduke Leopold Wilhelm in his Gallery at Brussels*, about 1651 |
| `games` | Pieter Bruegel the Elder, *Children's Games*, 1560 |
| `hunters` | Pieter Bruegel the Elder, *The Hunters in the Snow*, 1565 |
| `jatte` | Georges Seurat, *A Sunday on La Grande Jatte*, 1884 |
| `proverbs` | Pieter Bruegel the Elder, *Netherlandish Proverbs*, 1559 |
| `wedding` | Pieter Bruegel the Elder, *The Peasant Wedding*, 1567 |

## Results

Wins of six seeds a tier. The Claude models ran through Claude Code on a Max plan and the Astra models through Codex on a ChatGPT plan, with every tool off, so compare across the two with care. The saved attempts are in [evals/claude-code](../../evals/claude-code/) and [evals/codex](../../evals/codex/); all 216 regrade to the same score with `replay`.

| Tier | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 | GPT-6 Astra | GPT-6.3 Astra |
|---|---:|---:|---:|---:|---:|---:|
| 3 large changes | 1 | 3 | 3 | 4 | 3 | 5 |
| 5 small changes | 0 | 0 | 0 | 0 | 0 | 3 |
| 8 tiny changes | 0 | 0 | 0 | 0 | 0 | 1 |
