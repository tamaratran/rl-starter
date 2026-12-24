# Poker Showdown (`Whim/PokerShowdown-v0`)

![Poker Showdown preview](preview.gif)

Real televised heads-up poker, cut off just before the cards turn over. Both players' hole cards and the win-odds graphics are blacked out on every frame and the commentary is removed; **faces, posture, chips, the board and the betting graphics** stay. Predict who wins the hand, see the real showdown, and carry that read into the next hand of the **same match**.

## Built-in hands

`worlds/poker/assets/broadcast/` holds **35 hands** from six PokerGO *High Stakes Duel* broadcasts. Every one went to a river showdown (check–check, or bet and call); none is drawn or invented.

| Match | Players (0 left, 1 right) | Hands | Won by 0 / 1 |
|---|---|---:|---:|
| `hsd2-r1` High Stakes Duel II, Round 1 | Phil Hellmuth, Daniel Negreanu | 2 | 1 / 1 |
| `hsd2-r3` High Stakes Duel II, Round 3 | Phil Hellmuth, Daniel Negreanu | 6 | 2 / 4 |
| `hsd3-r2` High Stakes Duel III, Round 2 | Phil Hellmuth, Tom Dwan | 6 | 4 / 2 |
| `hsd3-r3` High Stakes Duel III, Round 3 | Phil Hellmuth, Tom Dwan | 5 | 1 / 4 |
| `hsd3-r5` High Stakes Duel III, Round 5 | Phil Hellmuth, Jason Koon | 11 | 8 / 3 |
| `hsd4-r1` High Stakes Duel IV, Round 1 | Daniel Negreanu, Eric Persson | 5 | 3 / 2 |

Player 0 wins 19 of the 35. Of the 14 hands with a river bet and call, the caller won 6.

How the hands were found and checked:

- Candidate hands were found by reading the broadcast's action boxes every two seconds, keeping hands whose river ended check–check or bet–call and dropping any with a fold or an all-in.
- `manifest.json` records, per hand, the source video, the window shown (`pre_start` to `pre_end`, which stops two seconds before the last river action is posted), the reveal window and the two mask boxes.
- The hole cards and board of every hand were checked by eye against the reveal frame (`revealed/<id>.jpg`). The winner is whatever `eval_cards.py` computes from those cards, and on all 35 it is the player the broadcast's own graphic shows at 100%.
- The source videos are not in the repository; `source_url` on each hand points to it.

Limits: these matches are widely covered, so a model may recall a hand; and with the cards hidden the winner is close to a coin flip, so scores near 50% are the expected result, not a failure of the environment.

## Environment

- **Observation (`1480×1280×3` `uint8` RGB)**: a storyboard of eight masked frames from the hand, in time order, two per row, each labelled with its number and the seconds left before the cut. The masked MP4 is in `info["masked_video"]`.
- **Action (`Discrete(2)`)**: `0` = left name plate, `1` = right.
- **`step(action)`** grades the pick (`1.0` or `0.0`) against the cards actually turned over, puts the reveal (hole cards, hand ranks, reveal frame and MP4, winner) in `info["last_reveal"]` and `info["history"]`, and moves to the next hand.
- **`reset(options={"session_id": "hsd3-r5"})`** plays one match; without it all 35 hands run in order. The benchmark (`python -m worlds.bench.extra --env poker`) plays each match as its own conversation, so the revealed history is always the same two players.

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
# Offline baselines: random, always0, always1, caller (pick whoever called the river bet)
uv run --all-extras python -m worlds.poker.evaluate --policy caller --seed 0

# Multi-turn Anthropic vision model (single continuous conversation across all hands)
ANTHROPIC_API_KEY=... uv run --all-extras python -m worlds.poker.evaluate --policy anthropic
```

With `--policy anthropic`, the model plays the entire match in **one continuous conversation**: after predicting Hand `t` from its masked storyboard, the evaluator sends back the real unmasked showdown reveal image and true hole cards so the model updates its behavioral profile of each player before Hand `t+1`.

## Ingesting Your Own Broadcast Session

```sh
uv run --all-extras python -m worlds.poker.ingest manifest.json ./my_match
POKER_DATASET=./my_match uv run --all-extras uvicorn worlds.poker.server:app --port 8000
```

Each hand in `manifest.json` specifies `pre_start`, `pre_end`, `reveal_start`, `reveal_end`, and `card_masks` (`[x1, y1, x2, y2]` boxes for hole cards, equity bars, and outs). `ingest.py` redacts every frame of the pre-showdown clip with `ffmpeg drawbox`, strips commentator audio, generates the eight-frame masked storyboard, cuts the unmasked reveal clip, and writes `hands.json`.
