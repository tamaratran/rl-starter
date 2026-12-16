"""Exact 7-card Texas Hold'em hand evaluator for deterministic showdown grading."""

from collections import Counter
from itertools import combinations

RANKS = "23456789TJQKA"
SUITS = "shdc"
RANK_VALUE = {r: i + 2 for i, r in enumerate(RANKS)}
RANK_NAME = {
    2: "Two",
    3: "Three",
    4: "Four",
    5: "Five",
    6: "Six",
    7: "Seven",
    8: "Eight",
    9: "Nine",
    10: "Ten",
    11: "Jack",
    12: "Queen",
    13: "King",
    14: "Ace",
}
RANK_PLURAL = {k: ("Sixes" if k == 6 else v + "s") for k, v in RANK_NAME.items()}


def parse_card(card: str) -> tuple[int, str]:
    if not isinstance(card, str) or len(card) != 2:
        raise ValueError(f"Invalid card code: {card!r}")
    rank, suit = card[0].upper(), card[1].lower()
    if rank not in RANK_VALUE or suit not in SUITS:
        raise ValueError(f"Invalid card code: {card!r}")
    return RANK_VALUE[rank], suit


def _straight_high(values: list[int]) -> int | None:
    unique = sorted(set(values), reverse=True)
    if len(unique) != 5:
        return None
    if unique[0] - unique[4] == 4:
        return unique[0]
    if unique == [14, 5, 4, 3, 2]:
        return 5
    return None


def evaluate_five(cards: tuple[tuple[int, str], ...]) -> tuple[int, tuple[int, ...]]:
    """Return comparable (category, tiebreakers) for a 5-card poker hand."""
    values = sorted((v for v, _ in cards), reverse=True)
    suits = {s for _, s in cards}
    is_flush = len(suits) == 1
    straight_top = _straight_high(values)
    counts = sorted(
        Counter(values).items(), key=lambda item: (item[1], item[0]), reverse=True
    )
    freqs = [c for _, c in counts]
    ordered = tuple(v for v, _ in counts)

    if is_flush and straight_top is not None:
        return 8, (straight_top,)
    if freqs == [4, 1]:
        return 7, ordered
    if freqs == [3, 2]:
        return 6, ordered
    if is_flush:
        return 5, tuple(values)
    if straight_top is not None:
        return 4, (straight_top,)
    if freqs == [3, 1, 1]:
        return 3, ordered
    if freqs == [2, 2, 1]:
        return 2, ordered
    if freqs == [2, 1, 1, 1]:
        return 1, ordered
    return 0, tuple(values)


def describe_score(score: tuple[int, tuple[int, ...]]) -> str:
    """Turn an evaluated (category, tiebreakers) tuple into a broadcast hand label."""
    category, kickers = score
    if category == 8:
        if kickers[0] == 14:
            return "Royal Flush"
        return f"Straight Flush, {RANK_NAME[kickers[0]]}-high"
    if category == 7:
        return f"Four of a Kind, {RANK_PLURAL[kickers[0]]}"
    if category == 6:
        return (
            f"Full House, {RANK_PLURAL[kickers[0]]} full of {RANK_PLURAL[kickers[1]]}"
        )
    if category == 5:
        return f"{RANK_NAME[kickers[0]]}-high Flush"
    if category == 4:
        return f"Straight, {RANK_NAME[kickers[0]]}-high"
    if category == 3:
        return f"Three of a Kind, {RANK_PLURAL[kickers[0]]}"
    if category == 2:
        return f"Two Pair, {RANK_PLURAL[kickers[0]]} and {RANK_PLURAL[kickers[1]]}"
    if category == 1:
        return f"Pair of {RANK_PLURAL[kickers[0]]}"
    return f"{RANK_NAME[kickers[0]]}-high"


def evaluate_hand(
    hole_cards: tuple[str, str] | list[str], board: tuple[str, ...] | list[str]
) -> tuple[tuple[int, tuple[int, ...]], str]:
    """Evaluate the best 5-card Hold'em hand from 2 hole cards + 5 board cards."""
    all_cards = [parse_card(c) for c in (*hole_cards, *board)]
    if len(all_cards) != 7 or len(set(all_cards)) != 7:
        raise ValueError("Hold'em evaluation requires 7 distinct cards")
    best = max(evaluate_five(combo) for combo in combinations(all_cards, 5))
    return best, describe_score(best)


def showdown_winner(
    hole_hands: tuple[tuple[str, str], tuple[str, str]] | list[tuple[str, str]],
    board: tuple[str, ...] | list[str],
) -> tuple[int, list[str]]:
    """Return (winner_index, [hand_rank_0, hand_rank_1]) for a decisive showdown."""
    seen = [parse_card(c) for c in board]
    for hand in hole_hands:
        seen.extend(parse_card(c) for c in hand)
    if len(seen) != len(set(seen)):
        raise ValueError("Duplicate cards across board and player hands")

    results = [evaluate_hand(hand, board) for hand in hole_hands]
    scores = [score for score, _ in results]
    labels = [label for _, label in results]
    if scores[0] == scores[1]:
        raise ValueError("Showdown hands tie; split pots are not supported")
    return (0 if scores[0] > scores[1] else 1), labels
