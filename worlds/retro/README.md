# Chess Retro

A chess position, and how many moves each side has made. Find a game from the normal starting position that reaches it exactly. This is the chess problem known as a proof game: nothing is left to judgement, since the submitted moves either are legal and end on the pictured position or are not.

![The game a position was made from, replayed beside it](preview.gif)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Retro-v0", plies=40, captures=9)
board, info = env.reset(seed=0)  # info["statement"]: the task in words
board, reward, done, _, verdict = env.step("e2e4 e7e5 ...")
```

- **Picture:** 644x700, the board from White's side with file and rank labels. The position is never given as text.
- **Answer:** every move of the game in order, each as the square left and the square reached (`e2e4`, `a7a8q`, castling as the king's move).
- **Sizes:** 12 moves each with at least 5 captures, 20 moves each with at least 9, 30 moves each with at least 14.
- **Verdict:** `reached the position`, `reached a different position`, `move N is illegal`, `sent N moves, not M` or `'x' is not a move`.
- **Any game counts.** The position is made by playing a random legal game that favours captures; a different legal game of the same length that ends on the same squares also wins. Castling rights and en passant squares are not compared.

`worlds.retro.replay(seed, text, plies=..., captures=...)` regrades any saved answer.

## Film a model's attempt

```sh
uv run --frozen --all-extras python -m worlds.retro.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
```
