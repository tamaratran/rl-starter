"""Predict the showdown winner of a poker broadcast hand with hole cards hidden."""

from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .hands import HANDS, Hand, load_dataset
from .render import HEIGHT, WIDTH, render_hand


def prompt_for(hand: Hand) -> str:
    """Build the model prompt from public pre-showdown hand information only."""
    p0, p1 = hand.players
    board = " ".join(hand.board) if hand.board else "(see broadcast frame)"
    streets = "\n".join(f"- {street}: {text}" for street, text in hand.actions.items())
    return (
        f"You are watching a televised No-Limit Hold'em poker hand ({hand.event}, {hand.stakes}) "
        f"frozen right before showdown with both players' hole cards and win percentages hidden.\n"
        f"Board: {board}\n"
        f"Pot: {hand.pot}\n"
        f"Player 0: {p0.name} ({p0.position}, stack {p0.stack}, {p0.status})\n"
        f"Player 1: {p1.name} ({p1.position}, stack {p1.stack}, {p1.status})\n"
        f"Action:\n{streets}\n"
        f"{hand.commentary}\n"
        f"Predict who wins at showdown: 0 for {p0.name} or 1 for {p1.name}."
    )


class PokerShowdown(gym.Env):
    """One-step showdown prediction on a masked poker stream broadcast frame.

    Observation: 960x540 RGB broadcast frame with hole cards & win percentages hidden.
    Action: Discrete(2) choosing Player 0 or Player 1 as the showdown winner.
    Reward: 1.0 if the predicted player wins the revealed showdown, else 0.0.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, dataset: str | Path | None = None, render_mode=None):
        self.render_mode = render_mode
        self.hands: tuple[Hand, ...] = (
            load_dataset(dataset) if dataset is not None else HANDS
        )
        self.by_id = {hand.id: i for i, hand in enumerate(self.hands)}
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.action_space = spaces.Discrete(2)
        self.hand: Hand | None = None
        self.guess: int | None = None
        self.done = True  # closed until reset

    def _select_hand(self, options: dict | None) -> Hand:
        if options and "hand" in options:
            key = options["hand"]
            if isinstance(key, int):
                if not 0 <= key < len(self.hands):
                    raise ValueError(f"Hand index out of range: {key}")
                return self.hands[key]
            if isinstance(key, str) and key in self.by_id:
                return self.hands[self.by_id[key]]
            raise ValueError(f"Unknown poker hand: {key!r}")
        index = int(self.np_random.integers(len(self.hands)))
        return self.hands[index]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.hand = self._select_hand(options)
        self.guess = None
        self.done = False
        obs = render_hand(self.hand, reveal=False)
        info = {
            "hand_id": self.hand.id,
            "title": self.hand.title,
            "event": self.hand.event,
            "stakes": self.hand.stakes,
            "pot": self.hand.pot,
            "board": list(self.hand.board),
            "players": [
                {
                    "seat": i,
                    "name": p.name,
                    "position": p.position,
                    "stack": p.stack,
                    "status": p.status,
                }
                for i, p in enumerate(self.hand.players)
            ],
            "actions": dict(self.hand.actions),
            "commentary": self.hand.commentary,
            "prompt": prompt_for(self.hand),
        }
        return obs, info

    def step(self, action):
        if self.done or self.hand is None:
            raise RuntimeError(
                "Reset the environment before predicting a showdown winner"
            )
        if isinstance(action, (bool, float)) or not self.action_space.contains(action):
            raise ValueError("Action must be 0 (Player 0) or 1 (Player 1)")
        pred = int(action)
        self.guess = pred
        self.done = True

        correct = pred == self.hand.winner
        reward = 1.0 if correct else 0.0
        obs = render_hand(self.hand, reveal=True, predicted=pred)
        info = {
            "hand_id": self.hand.id,
            "score": int(correct),
            "success": correct,
            "reason": (
                f"correctly predicted {self.hand.players[pred].name}"
                if correct
                else f"predicted {self.hand.players[pred].name}, but {self.hand.players[self.hand.winner].name} won"
            ),
            "predicted": pred,
            "predicted_name": self.hand.players[pred].name,
            "winner": self.hand.winner,
            "winner_name": self.hand.players[self.hand.winner].name,
            "hole_cards": [list(p.hole_cards) for p in self.hand.players],
            "hand_ranks": list(self.hand.hand_ranks),
            "explanation": self.hand.explanation,
        }
        return obs, reward, True, False, info

    def render(self):
        if self.hand is None:
            raise RuntimeError("Reset the environment before rendering")
        return render_hand(self.hand, reveal=self.done, predicted=self.guess)
