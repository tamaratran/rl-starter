# Poker Showdown

Watch a televised No-Limit Hold'em poker hand frozen right before showdown with both players' hole cards and win percentages hidden, and predict who wins the hand before the cards are revealed.

![Masked showdown prediction and reveal](preview.gif)

## Play in the browser

Launch the standalone player from the repository root and open http://127.0.0.1:8175/.

```sh
uv run --frozen --extra players uvicorn worlds.poker.server:app --port 8175
```

Press `1` or `2` to predict the winning player, then inspect the unmasked hole cards, evaluated 5-card hand ranks, and showdown breakdown.

## Use as a Gymnasium environment

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/PokerShowdown-v0")
obs, info = env.reset(seed=0)  # 960x540 RGB frame, hole cards hidden
reveal, reward, done, _, verdict = env.step(
    0
)  # 1.0 if Player 0 wins at showdown, else 0.0
```

- **Observation**: `960x540x3` `uint8` RGB broadcast frame showing the board, pot, player positions/stacks, street-by-street betting action, and booth commentary with RFID hole cards and win percentages masked.
- **Action**: `Discrete(2)` — `0` for Player 0 (left HUD) or `1` for Player 1 (right HUD).
- **Grading**: deterministic 1-step episode verified by the exact 7-card Hold'em hand evaluator (`worlds/poker/eval_cards.py`). After `step()`, `obs` and `render()` unmask both hole-card hands and display the verdict.

## Mask real poker stream broadcast videos

Use `worlds.poker.ingest` to turn any real poker broadcast video (`.mp4`, `.mkv`, `.webm`) plus a timestamped manifest of RFID card bounding boxes into a masked dataset for `Whim/PokerShowdown-v0`:

```sh
uv run --frozen --extra players python -m worlds.poker.ingest path/to/manifest.json datasets/poker-stream
```

Each hand entry in `manifest.json` specifies `video`, `showdown_time`, `reveal_time`, `card_masks` (`[[x1, y1, x2, y2], ...]`), `players`, and `winner`. Load the generated dataset directly:

```python
env = gym.make("Whim/PokerShowdown-v0", dataset="datasets/poker-stream")
```

## Evaluate a vision model or baseline

Run an offline baseline (`random`, `player0`, `player1`) or an Anthropic vision model (requires `ANTHROPIC_API_KEY`) across all masked hands:

```sh
uv run --frozen --extra players python -m worlds.poker.evaluate --policy random
uv run --frozen --extra players --extra vision python -m worlds.poker.evaluate --model anthropic:claude-sonnet-4-6 --output evals/poker/runs.jsonl
```
