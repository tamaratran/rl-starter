# Chess Retro

A chess position from a real master game, and how many moves each side has made. Find a game from the normal starting position that reaches it exactly. This is the chess problem known as a proof game: nothing is left to judgement, since the submitted moves either are legal and end on the pictured position or are not.

![The game a position was made from, replayed beside it](preview.gif)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Retro-v0", plies=48)
board, info = env.reset(seed=0)  # info["statement"]: the task in words
board, reward, done, _, verdict = env.step("e2e4 e7e5 ...")
```

- **Picture:** 644x700, the board from White's side with file and rank labels. The position is never given as text.
- **Answer:** every move of the game in order, each as the square left and the square reached (`e2e4`, `a7a8q`, castling as the king's move).
- **Sizes:** 20, 24 and 28 moves each.
- **Verdict:** `reached the position`, `reached a different position`, `move N is illegal`, `sent N moves, not M` or `'x' is not a move`.
- **Real games.** Each position is cut from a tournament game by one of 47 masters (`games.txt`, built by `games.py` from pgnmentor.com player files), and the verdict names the game. A position is kept only if every piece still on the board took the fewest moves it could to its square, so the only spare moves are those of pieces that were later captured. At least one piece has been captured for every three moves each side made. 200, 200 and 149 positions.
- **Any game counts.** A different legal game of the same length that ends on the same squares also wins. Castling rights and en passant squares are not compared. The length is not proven to be the shortest possible.

`worlds.retro.replay(seed, text, plies=...)` regrades any saved answer.

## Film a model's attempt

```sh
uv run --frozen --all-extras python -m worlds.retro.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
```
