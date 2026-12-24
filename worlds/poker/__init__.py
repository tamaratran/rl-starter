"""Whim/PokerShowdown-v0 — predict real televised heads-up showdowns before the cards turn over.

Every hand is real PokerGO *High Stakes Duel* footage that ended in a river showdown. The
observation is a storyboard of eight masked frames from the hand, in time order, with both
players' hole cards and win-odds graphics blacked out and the commentary removed; faces,
posture, chips, the board and the betting graphics stay.

At each step the agent predicts who wins the hand (``0`` left name plate, ``1`` right):
``step(action)`` grades it against the cards that were actually turned over (``1.0`` or
``0.0``), reveals them in ``info["last_reveal"]`` and ``info["history"]``, and moves to the
next hand. ``reset(options={"session_id": ...})`` plays the hands of one match only, so the
revealed history is a profile of the same two players.
"""

from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .hands import HANDS, Hand, load_dataset
from .render import HEIGHT, WIDTH, render_hand


class PokerShowdown(gym.Env):
    """Consecutive-hand televised poker broadcast showdown benchmark."""

    metadata: ClassVar[dict[str, object]] = {
        "render_modes": ["rgb_array"],
        "render_fps": 1,
    }

    def __init__(
        self,
        render_mode: str = "rgb_array",
        dataset: str | Path | None = None,
        hands: tuple[Hand, ...] | list[Hand] | None = None,
    ):
        super().__init__()
        self.render_mode = render_mode
        if hands is not None:
            self.hands: tuple[Hand, ...] = tuple(hands)
        elif dataset is not None:
            self.hands = load_dataset(dataset)
        else:
            self.hands = HANDS
        if not self.hands:
            raise ValueError("PokerShowdown requires at least one hand")

        self._by_id = {h.id: h for h in self.hands}
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.action_space = spaces.Discrete(2)

        self.session_hands: list[Hand] = []
        self.hand_index: int = 0
        self.hand: Hand | None = None
        self.guess: int | None = None
        self.done: bool = False
        self.score: int = 0
        self.history: list[dict] = []
        self._last_obs: np.ndarray | None = None

    def _public_info(self, hand: Hand, index: int) -> dict:
        """Spoiler-free metadata for the current unrevealed hand."""
        return {
            "session_id": hand.session_id,
            "session_title": hand.session_title,
            "hand_index": index,
            "num_hands": len(self.session_hands),
            "hand_id": hand.id,
            "title": hand.title,
            "event": hand.event,
            "stakes": hand.stakes,
            "pot": hand.pot,
            "board": list(hand.board),
            "players": [
                {
                    "index": i,
                    "name": p.name,
                    "position": p.position,
                    "stack": p.stack,
                    "status": p.status,
                }
                for i, p in enumerate(hand.players)
            ],
            "actions": dict(hand.actions),
            "commentary": hand.commentary,
            "masked_image": str(hand.masked_image) if hand.masked_image else None,
            "masked_video": str(hand.masked_video) if hand.masked_video else None,
            "source_url": hand.source_url,
            "score": self.score,
            "hands_played": len(self.history),
            "history": list(self.history),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}

        if "hand_id" in options:
            hand_id = options["hand_id"]
            if hand_id not in self._by_id:
                raise KeyError(f"Unknown hand_id: {hand_id!r}")
            self.session_hands = [self._by_id[hand_id]]
        elif "session_id" in options:
            wanted = options["session_id"]
            self.session_hands = [h for h in self.hands if h.session_id == wanted]
            if not self.session_hands:
                raise KeyError(f"Unknown session_id: {wanted!r}")
        elif options.get("single_hand"):
            idx = int(self.np_random.integers(0, len(self.hands)))
            self.session_hands = [self.hands[idx]]
        else:
            # Play consecutive hands from the same game in chronological order.
            self.session_hands = list(self.hands)

        self.hand_index = 0
        self.hand = self.session_hands[0]
        self.guess = None
        self.done = False
        self.score = 0
        self.history = []

        obs = render_hand(self.hand, reveal=False)
        self._last_obs = obs
        return obs, self._public_info(self.hand, 0)

    def step(self, action):
        if self.done or self.hand is None:
            raise RuntimeError(
                "Reset the environment before predicting a showdown winner"
            )
        if isinstance(action, (bool, float)) or not self.action_space.contains(action):
            raise ValueError("Action must be 0 (Player 0) or 1 (Player 1)")

        pred = int(action)
        current = self.hand
        self.guess = pred
        correct = pred == current.winner
        reward = 1.0 if correct else 0.0
        self.score += int(correct)

        reveal_record = {
            "hand_index": self.hand_index,
            "hand_id": current.id,
            "title": current.title,
            "pot": current.pot,
            "board": list(current.board),
            "predicted": pred,
            "predicted_name": current.players[pred].name,
            "winner": current.winner,
            "winner_name": current.players[current.winner].name,
            "correct": correct,
            "hole_cards": [list(p.hole_cards) for p in current.players],
            "hand_ranks": list(current.hand_ranks),
            "explanation": current.explanation,
            "revealed_image": (
                str(current.revealed_image) if current.revealed_image else None
            ),
            "revealed_video": (
                str(current.revealed_video) if current.revealed_video else None
            ),
        }
        self.history.append(reveal_record)

        self.hand_index += 1
        terminated = self.hand_index >= len(self.session_hands)

        if not terminated:
            self.hand = self.session_hands[self.hand_index]
            obs = render_hand(self.hand, reveal=False)
            self._last_obs = obs
            info = self._public_info(self.hand, self.hand_index)
            info.update(
                {
                    "last_reveal": reveal_record,
                    "correct": correct,
                    "accuracy": self.score / len(self.history),
                }
            )
            return obs, reward, False, False, info

        self.done = True
        obs = render_hand(current, reveal=True, predicted=pred)
        self._last_obs = obs
        total = len(self.session_hands)
        accuracy = self.score / total
        if total == 1:
            success = correct
        elif total >= 8:
            success = accuracy >= 0.65
        else:
            success = self.score > total // 2
        info = {
            "session_id": current.session_id,
            "session_title": current.session_title,
            "hand_index": self.hand_index - 1,
            "num_hands": total,
            "hand_id": current.id,
            "score": self.score,
            "hands_played": total,
            "accuracy": accuracy,
            "correct": correct,
            "success": success,
            "reason": (
                f"predicted {self.score}/{total} showdowns correctly ({accuracy:.0%})"
                if total > 1
                else (
                    f"correctly predicted {current.players[pred].name}"
                    if correct
                    else f"predicted {current.players[pred].name}, but {current.players[current.winner].name} won"
                )
            ),
            "predicted": pred,
            "predicted_name": current.players[pred].name,
            "winner": current.winner,
            "winner_name": current.players[current.winner].name,
            "hole_cards": reveal_record["hole_cards"],
            "hand_ranks": reveal_record["hand_ranks"],
            "explanation": current.explanation,
            "last_reveal": reveal_record,
            "history": list(self.history),
        }
        return obs, reward, True, False, info

    def render(self):
        if self._last_obs is not None:
            return self._last_obs.copy()
        if self.hand is None:
            return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        return render_hand(self.hand, reveal=self.done, predicted=self.guess)

    def close(self):
        pass
