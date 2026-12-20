# Proof Game

A chess position and how many moves each side has made. Exactly one game from the normal starting position reaches it in that many moves: find it. This is the chess problem known as a proof game, and nothing is left to judgement, since the submitted moves either are legal and end on the pictured position or are not.

![The game a position was made from, replayed beside it](preview.gif)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/ProofGame-v0", plies=8, tempo=True)
board, info = env.reset(seed=0)  # info["statement"]: the task in words
board, reward, done, _, verdict = env.step("e2e4 e7e5 ...")
```

- **Picture:** 644x756, a diagram as a chess problem book prints it: hatched dark squares, White's men in outline and Black's in solid ink, the stipulation above (`Proof game in 4.5 moves`), the side to move and the count of men (`(15+13)`) below. The position is never given as text.
- **Answer:** every move of the game in order, each as the square left and the square reached (`e2e4`, `a7a8q`, castling as the king's move).
- **Sizes:** 4, 4.5 and 5 moves each (8, 9 and 10 single moves). The 4-move ones are tempo problems.
- **Verdict:** `reached the position`, `reached a different position`, `move N is illegal`, `sent N moves, not M` or `'x' is not a move`.
- **One game.** Every position in `games.txt` and `tempo.txt` was composed by `games.py`, which tries every legal game of the stated length and keeps a position only when exactly one ends on it. Nothing is assumed: the search only skips games that can no longer get there, and the tests check it against a search with no skipping.
- **Tempo problems.** The positions in `tempo.txt` can also be reached by a shorter game, so the quickest way there comes out a move short and the wrong side is left to move. The one game of the stated length has to lose a move in the only way that works, such as a pawn stepping twice where once would do.
- **What is compared:** the piece on every square. Castling rights and en passant squares are not.

`worlds.proofgame.replay(seed, text, **VARIANTS[name])` regrades any saved answer.

## Film a model's attempt

```sh
uv run --frozen --all-extras python -m worlds.proofgame.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
```
