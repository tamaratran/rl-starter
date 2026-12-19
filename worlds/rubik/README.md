# Rubik

Solve a full Rubik's Cube from two pictures of it. The 3x3x3 is mixed by 25 random turns and the 4x4x4 by 40, so every face is scrambled. [Pyraminx](../pyraminx/) and [Pocket Cube](../pocket_cube/) stop at three turns.

![A 25-turn scramble being undone](preview.gif)

The preview undoes the scramble. Models are never given the scramble, only the pictures.

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Rubik-v0")  # size=4 for the 4x4x4
picture, info = env.reset(seed=0)  # options={"depth": 8} for a shorter scramble
picture, reward, solved, late, info = env.step(info["moves"].index("R'"))
```

- **Picture:** 720x400. Left: the cube on a table, showing top, front and right. Right: the same cube turned over, showing bottom, left and back. Together they show every sticker.
- **Action:** one turn, an index into `info["moves"]`: `U D L R F B`, each plain (a quarter clockwise seen face-on), with `'` (counter-clockwise) or `2` (half). The 4x4x4 adds `Uw`-style turns of the two outer layers, 36 in all.
- **Verdict:** `solved` when every face is one colour, `turn limit` after 300 turns. `worlds.rubik.replay(seed, size, depth, actions)` regrades any attempt.

## Film a model's attempt

```sh
uv run --frozen --all-extras python -m worlds.rubik.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
```

The film is rebuilt from the saved turns and refuses to write if the cube regrades differently from the saved score.

## Six models

Each model saw the two pictures, sent up to 60 turns, saw the new pictures, for up to 6 calls of 16,384 tokens. Three scrambles per row. [All results](../../evals/extra/README.md).

| Cube | Fable 5.2 | Haiku 5.5 | Opus 5.5 | Sonnet 5.5 | GPT-6 Astra | GPT-6.3 Astra |
|---|---:|---:|---:|---:|---:|---:|
| 3x3x3, 8 turns | 0/3 | 0/3 | 0/3 | 0/3 | 2/3 | 1/3 |
| 3x3x3, 25 turns | 0/3 | 0/3 | 0/3 | 0/3 | 3/3 | 1/3 |
| 4x4x4, 40 turns | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |

The Claude zeros are mostly not wrong solves. On every 3x3x3, Fable, Opus and Sonnet wrote out their working until the 16,384 tokens ran out and never sent a turn. In a one-off check with 40,000 tokens on one 8-turn scramble, Opus sent a first batch after 39,052 tokens and Sonnet still sent none.

## The giant cube

`gym.make("Whim/Rubik-v0", size=21)` is a 21x21x21: 2,646 stickers and 189 turns. Any size from 3 to 33 works. The picture is 1440x800 from five layers up. A number picks the layer counted in from the face, so `7R'` turns only the seventh layer in from the right and `11U` is the middle layer. It is mixed by 12 turns unless `depth` says otherwise, up to 1,000.

GPT-6.3 Astra through Codex on a ChatGPT plan, three scrambles a row, which is not directly comparable with the API table above ([how it was run](../../evals/codex/README.md)):

| Cube | GPT-6.3 Astra via Codex |
|---|---:|
| 21x21x21, 2 turns | 3/3 |
| 21x21x21, 6 turns | 3/3 |
| 21x21x21, 600 turns | 0/3 |
