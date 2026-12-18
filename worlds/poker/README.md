# Poker Showdown (`Whim/PokerShowdown-v0`)

![Poker Showdown preview](preview.gif)

Watch real televised poker broadcast clips right up to showdown with all RFID hole cards, win-equity bars, outs graphics, and commentator audio removed — keeping players' **faces, expressions, body language, chip movement, and public board/betting action** intact. Predict who wins each hand before cards are flipped, see the real showdown reveal, and carry that read into the next hand of the **same match**.

## Built-in Match

The default dataset (`worlds/poker/assets/hsd3/`) contains **4 consecutive decisive showdowns** in chronological order from PokerGO *High Stakes Duel II — Round 3* ($400,000 Heads-Up Match: **Phil Hellmuth** vs **Daniel Negreanu**, balanced 2–2):

1. **Hand 1 — Turn All-In Showdown** (`3♣ 3♠ 2♠ 5♣ T♥`, pot `325,200`)
2. **Hand 2 — River Raise & Call** (`3♠ 4♦ 9♥ 2♥ 3♥`, pot `38,000`)
3. **Hand 3 — Flop All-In Face-Off** (`9♠ 5♣ Q♠ K♠ 5♥`, pot `182,000`)
4. **Hand 4 — Match-Deciding Turn All-In** (`2♦ 7♠ 9♦ 8♥ 3♠`, pot `368,000`)

## Multi-Hand Profiling Environment

`Whim/PokerShowdown-v0` runs all consecutive hands of a match as **one multi-step episode**:

- **Observation (`960×540×3` `uint8` RGB)**: A 2×2 chronological masked keyframe storyboard sampled from the current hand's pre-showdown clip (`T-Xs` → `PRE-SHOWDOWN`), showing both players' faces, body language, public board, stacks, and betting line with hole cards and equity redacted. The full masked MP4 path is also exposed in `info["masked_video"]`.
- **Action (`Discrete(2)`)**: `0` = Left player (Phil Hellmuth), `1` = Right player (Daniel Negreanu).
- **Reveal-then-advance `step(action)`**:
  - Deterministically grades the prediction (`1.0` if correct, `0.0` otherwise) against exact 7-card Hold'em evaluation (`eval_cards.py`).
  - Returns hand `t`'s unmasked showdown reveal (actual hole cards, hand ranks, reveal frame/MP4, winner) in `info["last_reveal"]` and appends it to `info["history"]`.
  - Advances to hand `t+1` and returns its masked observation until the match ends, allowing agents to build a player profile across consecutive hands.

```python
import gymnasium as gym
import worlds  # registers Whim/* environments

env = gym.make("Whim/PokerShowdown-v0")
obs, info = env.reset(seed=0)
terminated = False
while not terminated:
    action = 0  # or your vision model / policy
    obs, reward, terminated, truncated, info = env.step(action)
    last = info["last_reveal"]
    print(
        f"Hand {last['hand_index'] + 1}: winner={last['winner_name']} ({last['hole_cards']})"
    )
```

## Real-Video Web Player

```sh
uv run --all-extras uvicorn worlds.poker.server:app --port 8000
```

Open `http://127.0.0.1:8000` to:
- Watch the **silent masked pre-showdown MP4** (looping/seekable) with faces and body language front and center — or toggle **Agent 2×2 Obs** to inspect the exact storyboard frame the Gym agent sees.
- Predict with `1` / `2` to switch to the **unmasked showdown reveal MP4** (with broadcast audio restored).
- Track every previously revealed hand's cards and outcomes in the **Table History & Profile** sidebar across the match.

## Multi-Turn Vision Model Evaluation

```sh
# Offline baseline
uv run --all-extras python -m worlds.poker.evaluate --policy random --seed 0

# Multi-turn Anthropic vision model (single continuous conversation across all hands)
ANTHROPIC_API_KEY=... uv run --all-extras python -m worlds.poker.evaluate --policy anthropic
```

With `--policy anthropic`, the model plays the entire match in **one continuous conversation**: after predicting Hand `t` from its masked storyboard, the evaluator sends back the real unmasked showdown reveal image and true hole cards so the model updates its behavioral profile of each player before Hand `t+1`.

## Ingesting Your Own Broadcast Session

```sh
uv run --all-extras python -m worlds.poker.ingest manifest.json ./my_match
POKER_DATASET=./my_match uv run --all-extras uvicorn worlds.poker.server:app --port 8000
```

Each hand in `manifest.json` specifies `pre_start`, `pre_end`, `reveal_start`, `reveal_end`, and `card_masks` (`[x1, y1, x2, y2]` boxes for hole cards, equity bars, and outs). `ingest.py` redacts every frame of the pre-showdown clip with `ffmpeg drawbox`, strips commentator audio, generates the 2×2 masked storyboard, cuts the unmasked reveal clip, and writes `hands.json`.
