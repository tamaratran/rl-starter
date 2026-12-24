"""Curated televised poker broadcast showdown hands and custom dataset loader."""

import json
from dataclasses import dataclass
from pathlib import Path

from .eval_cards import showdown_winner


@dataclass(frozen=True)
class Player:
    name: str
    position: str
    stack: str
    hole_cards: tuple[str, str]
    status: str
    color: tuple[int, int, int] = (76, 138, 210)


@dataclass(frozen=True)
class Hand:
    id: str
    title: str
    event: str
    stakes: str
    pot: str
    board: tuple[str, str, str, str, str]
    players: tuple[Player, Player]
    actions: dict[str, str]
    commentary: str
    explanation: str
    winner: int
    hand_ranks: tuple[str, str] = ("", "")
    masked_image: Path | None = None
    revealed_image: Path | None = None
    masked_video: Path | None = None
    revealed_video: Path | None = None
    session_id: str | None = None
    session_title: str | None = None
    source_url: str | None = None
    river_line: str = ""


def _resolve_dataset_asset(root: Path, rel: str | None) -> Path | None:
    """Resolve an asset path from hands.json and verify it stays inside ``root``."""
    if not rel:
        return None
    base = root.resolve()
    candidate = (base / rel).resolve()
    if not candidate.is_relative_to(base):
        raise ValueError(f"Asset path {rel!r} escapes dataset directory {base}")
    return candidate


def load_dataset(folder: str | Path) -> tuple[Hand, ...]:
    """Load a custom broadcast dataset created by `worlds.poker.ingest`."""
    root = Path(folder).resolve()
    manifest = json.loads((root / "hands.json").read_text())
    loaded: list[Hand] = []
    seen_ids: set[str] = set()
    for item in manifest["hands"]:
        hand_id = item["id"]
        if hand_id in seen_ids:
            raise ValueError(f"Duplicate hand id in dataset {root}: {hand_id!r}")
        seen_ids.add(hand_id)
        raw_players = item["players"]
        if len(raw_players) != 2:
            raise ValueError(
                f"Dataset hand {hand_id!r} must have exactly 2 players, got {len(raw_players)}"
            )
        players = tuple(
            Player(
                name=p["name"],
                position=p.get("position", f"SEAT {i + 1}"),
                stack=p.get("stack", ""),
                hole_cards=tuple(p.get("hole_cards", ("", ""))),
                status=p.get("status", "AT SHOWDOWN"),
                color=tuple(
                    p.get("color", (76, 138, 210) if i == 0 else (196, 86, 82))
                ),
            )
            for i, p in enumerate(raw_players)
        )
        board = tuple(item.get("board", ()))
        raw_winner = item["winner"]
        if isinstance(raw_winner, bool) or raw_winner not in (0, 1):
            raise ValueError(
                f"Dataset hand {hand_id!r}: winner must be 0 or 1, got {raw_winner!r}"
            )
        winner = int(raw_winner)
        hand_ranks = tuple(item.get("hand_ranks", ("", "")))
        if len(board) == 5 and all(
            len(p.hole_cards) == 2 and p.hole_cards[0] for p in players
        ):
            eval_winner, ranks = showdown_winner(
                [players[0].hole_cards, players[1].hole_cards], board
            )
            if eval_winner != winner:
                raise ValueError(
                    f"Dataset hand {item['id']!r}: manifest winner {winner} != evaluator {eval_winner}"
                )
            hand_ranks = (ranks[0], ranks[1])
        masked = _resolve_dataset_asset(root, item.get("masked_image"))
        revealed = _resolve_dataset_asset(root, item.get("revealed_image"))
        masked_video = _resolve_dataset_asset(root, item.get("masked_video"))
        revealed_video = _resolve_dataset_asset(root, item.get("revealed_video"))
        loaded.append(
            Hand(
                id=item["id"],
                title=item.get("title", item["id"]),
                event=item.get("event", "Poker Broadcast"),
                stakes=item.get("stakes", ""),
                pot=item.get("pot", ""),
                board=board,
                players=(players[0], players[1]),
                actions=item.get("actions", {}),
                commentary=item.get("commentary", ""),
                explanation=item.get("explanation", ""),
                winner=winner,
                hand_ranks=(hand_ranks[0], hand_ranks[1]),
                masked_image=masked,
                revealed_image=revealed,
                masked_video=masked_video,
                revealed_video=revealed_video,
                session_id=item.get("session_id") or manifest.get("session_id"),
                session_title=item.get("session_title")
                or manifest.get("session_title"),
                source_url=item.get("source_url") or manifest.get("source_url"),
                river_line=item.get("river_line", ""),
            )
        )
    if not loaded:
        raise ValueError(f"No hands found in dataset {root}")
    return tuple(loaded)


BUILTIN_DATASET_DIR = Path(__file__).parent / "assets" / "broadcast"
HANDS: tuple[Hand, ...] = (
    load_dataset(BUILTIN_DATASET_DIR)
    if (BUILTIN_DATASET_DIR / "hands.json").exists()
    else ()
)
SESSIONS: tuple[str, ...] = tuple(dict.fromkeys(h.session_id for h in HANDS))
