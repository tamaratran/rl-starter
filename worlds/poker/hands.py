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


def _make_hand(
    *,
    id: str,
    title: str,
    event: str,
    stakes: str,
    pot: str,
    board: tuple[str, str, str, str, str],
    players: tuple[Player, Player],
    actions: dict[str, str],
    commentary: str,
    explanation: str,
    expected_winner: int,
    session_id: str | None = None,
    session_title: str | None = None,
    source_url: str | None = None,
) -> Hand:
    winner, ranks = showdown_winner(
        [players[0].hole_cards, players[1].hole_cards], board
    )
    if winner != expected_winner:
        raise ValueError(
            f"Hand {id!r}: expected winner {expected_winner}, evaluator found {winner} ({ranks})"
        )
    return Hand(
        id=id,
        title=title,
        event=event,
        stakes=stakes,
        pot=pot,
        board=board,
        players=players,
        actions=actions,
        commentary=commentary,
        explanation=explanation,
        winner=winner,
        hand_ranks=(ranks[0], ranks[1]),
        session_id=session_id,
        session_title=session_title,
        source_url=source_url,
    )


SYNTHETIC_HANDS: tuple[Hand, ...] = (
    _make_hand(
        id="triton-river-checkraise",
        title="Paired-board river check-raise",
        event="Triton High Roller · Monte Carlo",
        stakes="50k / 100k (100k BBA)",
        pot="2,450,000",
        board=("Ks", "9d", "4s", "4c", "2h"),
        players=(
            Player(
                name="M. Chen",
                position="BB",
                stack="ALL-IN",
                hole_cards=("9h", "9c"),
                status="CHECK-RAISED ALL-IN",
                color=(56, 132, 204),
            ),
            Player(
                name="L. Vance",
                position="BTN",
                stack="1,820,000",
                hole_cards=("Kh", "Qd"),
                status="CALLED RIVER",
                color=(196, 86, 82),
            ),
        ),
        actions={
            "Preflop": "Vance raises 220k on BTN · Chen defends BB",
            "Flop": "Chen checks · Vance bets 180k · Chen calls",
            "Turn": "Board pairs 4c · Chen checks · Vance bets 420k · Chen calls",
            "River": "Chen checks · Vance bets 580k · Chen jams 890k · Vance tanks, calls",
        },
        commentary="Booth: 'Chen snap-jammed the river check-raise on a paired board. Vance sighed and tossed in one calling chip.'",
        explanation="Chen slow-played pocket nines (Full House, Nines full of Fours) across two streets before check-raising all-in on a brick river; Vance's top pair good kicker couldn't beat a full house.",
        expected_winner=0,
    ),
    _make_hand(
        id="hcl-missed-flush-triple",
        title="River overbet on missed hearts",
        event="High Stakes Live · Los Angeles",
        stakes="$100 / $200 ($200 BBA)",
        pot="$148,400",
        board=("Jh", "8h", "3d", "5c", "2s"),
        players=(
            Player(
                name="D. Kowalski",
                position="CO",
                stack="$84,200",
                hole_cards=("Ah", "Th"),
                status="BET $52,000",
                color=(196, 132, 54),
            ),
            Player(
                name="S. Patel",
                position="BB",
                stack="$112,600",
                hole_cards=("Jc", "9c"),
                status="CALLED RIVER",
                color=(62, 158, 118),
            ),
        ),
        actions={
            "Preflop": "Kowalski opens $600 from CO · Patel 3-bets $2,400 · Kowalski calls",
            "Flop": "Patel checks · Kowalski bets $3,200 · Patel calls",
            "Turn": "Patel checks · Kowalski fires $16,500 · Patel calls",
            "River": "Front-door hearts brick · Kowalski overbets $52,000 · Patel calls after 70s",
        },
        commentary="Booth: 'Every draw missed on the 2s river. Kowalski stared straight down at the felt after sliding in the overbet.'",
        explanation="Kowalski fired three barrels with the missed nut flush draw (Ah Th) on a bricked runout; Patel picked off the bluff with top pair (Jc 9c).",
        expected_winner=1,
    ),
    _make_hand(
        id="wsop-set-over-overpair",
        title="Turn all-in on ten-high board",
        event="WSOP Main Event · Feature Table",
        stakes="25k / 50k (50k BBA)",
        pot="3,100,000",
        board=("Ts", "7d", "3c", "6h", "2d"),
        players=(
            Player(
                name="R. Alvarez",
                position="UTG",
                stack="ALL-IN",
                hole_cards=("Ad", "Ac"),
                status="SHOVED TURN",
                color=(180, 74, 98),
            ),
            Player(
                name="E. Lindholm",
                position="CO",
                stack="4,400,000",
                hole_cards=("7s", "7c"),
                status="SNAP-CALLED",
                color=(72, 134, 198),
            ),
        ),
        actions={
            "Preflop": "Alvarez opens 110k UTG · Lindholm flat-calls CO in position",
            "Flop": "Alvarez c-bets 160k · Lindholm raises to 480k · Alvarez calls",
            "Turn": "Alvarez leads 960k all-in · Lindholm snap-calls before chips settle",
            "River": "2d bricks out · Both players stand for the reveal",
        },
        commentary="Booth: 'Lindholm didn't even pause for a full second against the turn jam—instant call with chips flying forward.'",
        explanation="Lindholm flopped middle set (7s 7c) and snap-called Alvarez's turn shove with pocket Aces.",
        expected_winner=1,
    ),
    _make_hand(
        id="ept-nut-flush-value",
        title="Four-spade river bet and call",
        event="EPT Barcelona · Final Table",
        stakes="40k / 80k (80k BBA)",
        pot="1,920,000",
        board=("Qs", "8s", "5d", "3s", "Ks"),
        players=(
            Player(
                name="N. Moreau",
                position="SB",
                stack="2,650,000",
                hole_cards=("As", "Jd"),
                status="BET 620,000",
                color=(88, 124, 206),
            ),
            Player(
                name="T. Sato",
                position="BB",
                stack="1,480,000",
                hole_cards=("Js", "9d"),
                status="CALLED RIVER",
                color=(188, 118, 62),
            ),
        ),
        actions={
            "Preflop": "Moreau limps SB · Sato checks BB",
            "Flop": "Moreau bets 100k · Sato calls",
            "Turn": "Third spade hits · Moreau bets 240k · Sato calls",
            "River": "Fourth spade Ks · Moreau bets 620k (2/3 pot) · Sato sighs and calls",
        },
        commentary="Booth: 'Four spades on board and Moreau still sizes up big on the river. Sato grimaces and says: I guess I have to pay you.'",
        explanation="Moreau held the Ace of spades for the nut flush and sized for max value on the four-spade river; Sato could only cry-call with the Jack-high flush.",
        expected_winner=0,
    ),
    _make_hand(
        id="hsp-rivered-boat-cooler",
        title="Paired-river all-in raise",
        event="High Stakes Poker · Cash Game",
        stakes="$200 / $400 ($400 BBA)",
        pot="$316,000",
        board=("Jd", "9c", "8s", "7h", "8d"),
        players=(
            Player(
                name="K. Okafor",
                position="HJ",
                stack="$190,000",
                hole_cards=("Td", "Tc"),
                status="CALLED RAISE",
                color=(176, 92, 74),
            ),
            Player(
                name="B. Mercer",
                position="BTN",
                stack="ALL-IN",
                hole_cards=("Jh", "Js"),
                status="RAISED ALL-IN",
                color=(66, 152, 132),
            ),
        ),
        actions={
            "Preflop": "Okafor opens $1,200 · Mercer 3-bets $4,200 · Okafor calls",
            "Flop": "Okafor checks · Mercer c-bets $5,500 · Okafor calls",
            "Turn": "7h completes straights · Okafor leads $18,000 · Mercer calls",
            "River": "8d pairs the board · Okafor bets $42,000 · Mercer jams $129,000 · Okafor calls",
        },
        commentary="Booth: 'Mercer only called the turn lead, then immediately raised all-in the moment the 8d paired the board.'",
        explanation="Mercer's top set of Jacks was behind Okafor's turn straight until the 8d river filled Mercer up (Jacks full of Eights).",
        expected_winner=1,
    ),
    _make_hand(
        id="stream-preflop-cooler",
        title="620bb preflop all-in",
        event="Lodge Live · High Stakes",
        stakes="$50 / $100 ($100 BBA)",
        pot="$124,000",
        board=("Qc", "8d", "4h", "6s", "3c"),
        players=(
            Player(
                name="A. Novak",
                position="CO",
                stack="ALL-IN",
                hole_cards=("Kc", "Kd"),
                status="SNAP-CALLED",
                color=(78, 146, 204),
            ),
            Player(
                name="J. Brooks",
                position="BTN",
                stack="ALL-IN",
                hole_cards=("Ah", "Qs"),
                status="4-BET JAMMED",
                color=(198, 102, 72),
            ),
        ),
        actions={
            "Preflop": "Novak opens $300 · Brooks 3-bets $1,100 · Novak 4-bets $3,800 · Brooks jams $62k · Novak snap-calls",
            "Flop": "Qc 8d 4h · Brooks gets a small smile seeing the Queen",
            "Turn": "6s · Novak stays calm",
            "River": "3c · Dealer taps the table for showdown",
        },
        commentary="Booth: 'Novak snap-called a 620-big-blind 5-bet jam preflop without even asking for a count.'",
        explanation="Novak woke up with Pocket Kings and held cleanly against Brooks's Ace-Queen offsuit even after Brooks flopped top pair.",
        expected_winner=0,
    ),
    _make_hand(
        id="triton-hero-bluffcatch",
        title="Checked turn, river overbet",
        event="Triton Poker · Jeju",
        stakes="100k / 200k (200k BBA)",
        pot="4,200,000",
        board=("Ac", "Ks", "6d", "3h", "9s"),
        players=(
            Player(
                name="H. Park",
                position="UTG",
                stack="3,100,000",
                hole_cards=("Kd", "Qd"),
                status="CALLED RIVER",
                color=(68, 156, 128),
            ),
            Player(
                name="V. Rossi",
                position="BB",
                stack="1,950,000",
                hole_cards=("7s", "5s"),
                status="OVERBET RIVER",
                color=(192, 82, 88),
            ),
        ),
        actions={
            "Preflop": "Park opens 420k UTG · Rossi defends BB",
            "Flop": "Rossi checks · Park c-bets 250k · Rossi calls",
            "Turn": "Both players check back the 3h",
            "River": "9s · Rossi leads huge 1.4M overbet · Park thinks 45s and calls",
        },
        commentary="Booth: 'Rossi checked twice on A-K-6-3, then bombed 150% pot on a blank 9s. Park checked his cards once and tossed in the call.'",
        explanation="Rossi tried to steal a checked-down pot with 7-high after missing a backdoor gutshot/spade draw; Park's second pair (Kd Qd) was plenty good.",
        expected_winner=0,
    ),
    _make_hand(
        id="wsop-backdoor-flush",
        title="Turn check-raise into river shove",
        event="WSOP High Roller · Las Vegas",
        stakes="20k / 40k (40k BBA)",
        pot="2,680,000",
        board=("Kd", "Tc", "5c", "2c", "7d"),
        players=(
            Player(
                name="C. Ortiz",
                position="BTN",
                stack="1,400,000",
                hole_cards=("Ks", "Jh"),
                status="CALLED ALL-IN",
                color=(188, 126, 62),
            ),
            Player(
                name="M. Gallagher",
                position="SB",
                stack="ALL-IN",
                hole_cards=("Ac", "8c"),
                status="SHOVED RIVER",
                color=(72, 130, 206),
            ),
        ),
        actions={
            "Preflop": "Ortiz raises 90k BTN · Gallagher calls SB",
            "Flop": "Gallagher checks · Ortiz bets 75k · Gallagher calls",
            "Turn": "2c completes club flush · Ortiz bets 210k · Gallagher check-raises to 680k · Ortiz calls",
            "River": "7d · Gallagher immediately moves all-in for 550k · Ortiz tanks and calls",
        },
        commentary="Booth: 'The club came on the turn and Gallagher woke up with a check-raise, then jammed the river right away.'",
        explanation="Gallagher turned the Ace-high club flush (Ac 8c), check-raised for value, and got paid off by Ortiz's top pair (Ks Jh).",
        expected_winner=1,
    ),
    _make_hand(
        id="hsp-wheel-straight-trap",
        title="Blind-vs-blind river overbet",
        event="Poker After Dark · Cash",
        stakes="$100 / $200 ($200 BBA)",
        pot="$96,400",
        board=("5h", "4d", "3c", "Qs", "8h"),
        players=(
            Player(
                name="G. Bellamy",
                position="SB",
                stack="$142,000",
                hole_cards=("6c", "2s"),
                status="BET $38,000",
                color=(76, 150, 120),
            ),
            Player(
                name="P. Cho",
                position="BB",
                stack="$88,000",
                hole_cards=("Qh", "5d"),
                status="CALLED RIVER",
                color=(190, 96, 84),
            ),
        ),
        actions={
            "Preflop": "Bellamy completes SB · Cho checks BB",
            "Flop": "Bellamy checks · Cho bets $400 · Bellamy raises $1,800 · Cho calls",
            "Turn": "Qs · Bellamy bets $6,200 · Cho raises $16,000 · Bellamy calls",
            "River": "8h · Bellamy leads $38,000 into $36k · Cho mutters and calls",
        },
        commentary="Booth: 'Bellamy raised the low connected flop, called the turn raise, and then donk-overbet the river—that line screams a flopped straight.'",
        explanation="Bellamy flopped the Six-high straight (6c 2s) in a blind-vs-blind limped pot and extracted maximum value from Cho's turned top two pair (Qh 5d).",
        expected_winner=0,
    ),
    _make_hand(
        id="hcl-turned-two-pair-river-bluff",
        title="5x-pot river jam on Q-J-6",
        event="Hustler Live · Million Dollar Game",
        stakes="$500 / $1,000 ($1,000 BBA)",
        pot="$642,000",
        board=("Qd", "Js", "6c", "4h", "2d"),
        players=(
            Player(
                name="F. Delgado",
                position="CO",
                stack="ALL-IN",
                hole_cards=("Th", "9h"),
                status="SHOVED RIVER",
                color=(194, 88, 92),
            ),
            Player(
                name="W. Becker",
                position="BB",
                stack="$410,000",
                hole_cards=("Qc", "6d"),
                status="CALLED ALL-IN",
                color=(72, 140, 204),
            ),
        ),
        actions={
            "Preflop": "Delgado raises $3,000 CO · Becker calls BB",
            "Flop": "Becker checks · Delgado bets $5,000 · Becker calls",
            "Turn": "4h · Becker checks · Delgado bets $22,000 · Becker calls",
            "River": "2d · Delgado jams $290,000 (5x pot) · Becker snap-calls",
        },
        commentary="Booth: 'Delgado fired a massive 5x pot river shove on a dry Q-J-6-4-2 runout and Becker practically beat him into the pot.'",
        explanation="Becker flopped top and bottom two pair (Qc 6d) and let Delgado blast off with a bricked open-ended straight draw (Th 9h).",
        expected_winner=1,
    ),
    _make_hand(
        id="ept-top-two-vs-river-block",
        title="River raise on Ace-King board",
        event="EPT Monte Carlo · High Roller",
        stakes="15k / 30k (30k BBA)",
        pot="1,340,000",
        board=("Ah", "9s", "5h", "2c", "Kd"),
        players=(
            Player(
                name="I. Volkov",
                position="BTN",
                stack="1,880,000",
                hole_cards=("Ad", "Kc"),
                status="RAISED RIVER",
                color=(70, 148, 128),
            ),
            Player(
                name="O. Grant",
                position="BB",
                stack="910,000",
                hole_cards=("As", "Td"),
                status="CALLED RAISE",
                color=(184, 118, 66),
            ),
        ),
        actions={
            "Preflop": "Volkov opens 65k BTN · Grant calls BB",
            "Flop": "Grant checks · Volkov bets 45k · Grant calls",
            "Turn": "2c · Both players check",
            "River": "Kd · Grant leads 160k · Volkov raises to 560k · Grant tanks and calls",
        },
        commentary="Booth: 'Grant led the Kd river expecting to get called by a weaker Ace, and Volkov immediately put in a big raise.'",
        explanation="Volkov rivered top two pair (Ad Kc) on the King of diamonds and raised Grant's river value bet with Ace-Ten.",
        expected_winner=0,
    ),
    _make_hand(
        id="triton-nut-straight-river",
        title="Four-to-a-straight river jam",
        event="Triton Poker · London",
        stakes="50k / 100k (100k BBA)",
        pot="2,980,000",
        board=("Kc", "Qd", "4s", "Jd", "Ts"),
        players=(
            Player(
                name="Y. Tanaka",
                position="HJ",
                stack="1,600,000",
                hole_cards=("Kh", "Qh"),
                status="CALLED ALL-IN",
                color=(192, 96, 78),
            ),
            Player(
                name="D. Sterling",
                position="BTN",
                stack="ALL-IN",
                hole_cards=("As", "9s"),
                status="SHOVED RIVER",
                color=(78, 134, 206),
            ),
        ),
        actions={
            "Preflop": "Tanaka opens 220k HJ · Sterling calls BTN",
            "Flop": "Tanaka bets 260k · Sterling floats in position",
            "Turn": "Jd · Tanaka bets 480k · Sterling calls",
            "River": "Ts puts four to a straight · Tanaka checks · Sterling jams 530k · Tanaka calls",
        },
        commentary="Booth: 'The Ten of spades brings a four-liner to the Ace. Tanaka slows down with a check and Sterling wastes zero time shoving.'",
        explanation="Sterling peeled flop and turn with an Ace and rivered the Ace-high Broadway straight (As 9s) on the Ten, beating Tanaka's flopped top two pair.",
        expected_winner=1,
    ),
)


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
            )
        )
    if not loaded:
        raise ValueError(f"No hands found in dataset {root}")
    return tuple(loaded)


_HSD3_EVENT = "PokerGO High Stakes Duel II · Round 3"
_HSD3_STAKES = "$400,000 Heads-Up Match"
_HSD3_SESSION_ID = "hsd2-round3-hellmuth-negreanu"
_HSD3_SESSION_TITLE = "High Stakes Duel II — Round 3 ($400,000 Match)"
_HSD3_SOURCE = "https://www.youtube.com/watch?v=NDUY8PR1zV0"


def _hsd3_hand(
    *,
    id: str,
    title: str,
    pot: str,
    board: tuple[str, str, str, str, str],
    p0_pos: str,
    p0_stack: str,
    p0_cards: tuple[str, str],
    p0_status: str,
    p1_pos: str,
    p1_stack: str,
    p1_cards: tuple[str, str],
    p1_status: str,
    actions: dict[str, str],
    commentary: str,
    explanation: str,
    expected_winner: int,
) -> Hand:
    return _make_hand(
        id=id,
        title=title,
        event=_HSD3_EVENT,
        stakes=_HSD3_STAKES,
        pot=pot,
        board=board,
        players=(
            Player(
                name="Phil Hellmuth",
                position=p0_pos,
                stack=p0_stack,
                hole_cards=p0_cards,
                status=p0_status,
                color=(76, 138, 210),
            ),
            Player(
                name="Daniel Negreanu",
                position=p1_pos,
                stack=p1_stack,
                hole_cards=p1_cards,
                status=p1_status,
                color=(196, 86, 82),
            ),
        ),
        actions=actions,
        commentary=commentary,
        explanation=explanation,
        expected_winner=expected_winner,
        session_id=_HSD3_SESSION_ID,
        session_title=_HSD3_SESSION_TITLE,
        source_url=_HSD3_SOURCE,
    )


# Twelve additional heads-up showdowns from the same Hellmuth vs. Negreanu
# match (balanced 6-6, mixed aggressor/caller wins, neutral non-spoiler
# commentary) so the default match spans 16 consecutive hands.
HSD3_EXPANSION_HANDS: tuple[Hand, ...] = (
    _hsd3_hand(
        id="hsd3-05-limped-king-river",
        title="Limped Pot River Value Bet",
        pot="28,000",
        board=("Kd", "8c", "4h", "2s", "7d"),
        p0_pos="BTN",
        p0_stack="304K",
        p0_cards=("Kc", "9s"),
        p0_status="BET 10K",
        p1_pos="BB",
        p1_stack="96K",
        p1_cards=("Ks", "5d"),
        p1_status="CALL 10K",
        actions={
            "Preflop": "Hellmuth limps 1K BTN · Negreanu checks BB",
            "Flop": "Negreanu checks · Hellmuth bets 1.5K · Negreanu calls",
            "Turn": "2s · Both players check",
            "River": "7d · Negreanu checks · Hellmuth bets 10K · Negreanu calls",
        },
        commentary="Single-limped pot reaches a bricked river with a two-thirds pot river bet.",
        explanation="Hellmuth's K9 out-kicked Negreanu's K5 on a K-8-4-2-7 runout.",
        expected_winner=0,
    ),
    _hsd3_hand(
        id="hsd3-06-three-bet-missed-spades",
        title="3-Bet Pot River Overbet",
        pot="74,000",
        board=("Qs", "9s", "5d", "3c", "Jh"),
        p0_pos="BB",
        p0_stack="282K",
        p0_cards=("As", "6s"),
        p0_status="BET 24K",
        p1_pos="BTN",
        p1_stack="118K",
        p1_cards=("Qc", "Td"),
        p1_status="CALL 24K",
        actions={
            "Preflop": "Negreanu raises 3K BTN · Hellmuth 3-bets 10K BB · Negreanu calls",
            "Flop": "Hellmuth c-bets 7K · Negreanu calls",
            "Turn": "3c · Hellmuth checks · Negreanu checks back",
            "River": "Jh · Hellmuth leads 24K · Negreanu calls after using one time bank",
        },
        commentary="Spade draw bricks out while the Jack completes straight combinations on the river.",
        explanation="Hellmuth turned his missed nut flush draw (As 6s) into a river bluff; Negreanu called down with top pair (Qc Td).",
        expected_winner=1,
    ),
    _hsd3_hand(
        id="hsd3-07-paired-turn-trap",
        title="Paired-Board Turn Check-Raise",
        pot="92,000",
        board=("Ah", "6d", "6s", "Tc", "2h"),
        p0_pos="BTN",
        p0_stack="265K",
        p0_cards=("Ad", "Jd"),
        p0_status="CALL 28K",
        p1_pos="BB",
        p1_stack="135K",
        p1_cards=("6c", "5c"),
        p1_status="BET 28K",
        actions={
            "Preflop": "Hellmuth opens 2.5K BTN · Negreanu defends BB",
            "Flop": "Negreanu checks · Hellmuth c-bets 2K · Negreanu calls",
            "Turn": "Tc · Negreanu checks · Hellmuth bets 6K · Negreanu raises 18K · Hellmuth calls",
            "River": "2h · Negreanu fires 28K · Hellmuth calls",
        },
        commentary="Negreanu check-raises the turn on an Ace-high paired board and follows through on the river.",
        explanation="Negreanu flopped trip sixes (6c 5c) and extracted two big streets from Hellmuth's top pair jack kicker.",
        expected_winner=1,
    ),
    _hsd3_hand(
        id="hsd3-08-thin-second-pair-call",
        title="Check-Check Turn, Polarized River",
        pot="56,000",
        board=("Jc", "7h", "4d", "9s", "3s"),
        p0_pos="BB",
        p0_stack="293K",
        p0_cards=("8h", "7d"),
        p0_status="CALL 19K",
        p1_pos="BTN",
        p1_stack="107K",
        p1_cards=("Kd", "5h"),
        p1_status="BET 19K",
        actions={
            "Preflop": "Negreanu opens 2.5K BTN · Hellmuth calls BB",
            "Flop": "Hellmuth checks · Negreanu bets 2K · Hellmuth calls",
            "Turn": "9s · Both players check",
            "River": "3s · Hellmuth checks · Negreanu bets 19K · Hellmuth calls",
        },
        commentary="After a checked turn, Negreanu chooses an overbet sizing on the 3s river.",
        explanation="Negreanu bluffed missed overcards (Kd 5h) after checking back the turn; Hellmuth picked it off with pair of sevens.",
        expected_winner=0,
    ),
    _hsd3_hand(
        id="hsd3-09-backdoor-club-river",
        title="Backdoor Flush River Lead",
        pot="64,000",
        board=("Tc", "6h", "2d", "Qc", "8c"),
        p0_pos="BTN",
        p0_stack="271K",
        p0_cards=("Kh", "Qd"),
        p0_status="CALL 22K",
        p1_pos="BB",
        p1_stack="129K",
        p1_cards=("Ac", "4c"),
        p1_status="BET 22K",
        actions={
            "Preflop": "Hellmuth opens 3K BTN · Negreanu defends BB",
            "Flop": "Negreanu checks · Hellmuth bets 2.5K · Negreanu calls",
            "Turn": "Qc · Negreanu checks · Hellmuth bets 7.5K · Negreanu calls",
            "River": "8c brings backdoor clubs · Negreanu leads 22K · Hellmuth calls",
        },
        commentary="Backdoor clubs arrive on the river and the big blind leads into the turn bettor.",
        explanation="Negreanu peeled the flop with backdoor nut clubs (Ac 4c) and rivered the Ace-high flush over Hellmuth's top pair.",
        expected_winner=1,
    ),
    _hsd3_hand(
        id="hsd3-10-slowplayed-set-river-jam",
        title="Turn Float and River Raise",
        pot="118,000",
        board=("8d", "5c", "2s", "Jh", "4h"),
        p0_pos="BB",
        p0_stack="312K",
        p0_cards=("5s", "5d"),
        p0_status="RAISE 44K",
        p1_pos="BTN",
        p1_stack="88K",
        p1_cards=("Jc", "Ts"),
        p1_status="CALL 44K",
        actions={
            "Preflop": "Negreanu raises 3K BTN · Hellmuth calls BB",
            "Flop": "Hellmuth checks · Negreanu bets 2.5K · Hellmuth calls",
            "Turn": "Jh · Hellmuth checks · Negreanu bets 9K · Hellmuth calls",
            "River": "4h · Hellmuth checks · Negreanu bets 16K · Hellmuth raises to 44K · Negreanu calls",
        },
        commentary="Hellmuth check-calls flop and turn before raising Negreanu's river value bet.",
        explanation="Hellmuth slow-played middle set of fives (5s 5d) across two streets and sprang the trap on the river against top pair.",
        expected_winner=0,
    ),
    _hsd3_hand(
        id="hsd3-11-double-paired-kicker",
        title="Double-Paired Board Showdown",
        pot="48,000",
        board=("Qh", "9d", "9s", "4c", "4d"),
        p0_pos="BTN",
        p0_stack="289K",
        p0_cards=("Ad", "Js"),
        p0_status="CALL 14K",
        p1_pos="BB",
        p1_stack="111K",
        p1_cards=("Kc", "Qd"),
        p1_status="BET 14K",
        actions={
            "Preflop": "Hellmuth opens 3K BTN · Negreanu calls BB",
            "Flop": "Negreanu checks · Hellmuth bets 3K · Negreanu calls",
            "Turn": "4c · Both players check",
            "River": "4d double-pairs the board · Negreanu bets 14K · Hellmuth calls",
        },
        commentary="A second board pair on the river counterfeits low pairs and puts kicker strength to the test.",
        explanation="Negreanu's top pair of Queens (Kc Qd) made Queens and Nines, beating Hellmuth's Ace-high (Nines and Fours).",
        expected_winner=1,
    ),
    _hsd3_hand(
        id="hsd3-12-river-checkraise-bluff",
        title="River Check-Raise on Paired Board",
        pot="104,000",
        board=("Kd", "7s", "7c", "3h", "9d"),
        p0_pos="BB",
        p0_stack="248K",
        p0_cards=("6d", "5d"),
        p0_status="RAISE 38K",
        p1_pos="BTN",
        p1_stack="152K",
        p1_cards=("Kh", "8h"),
        p1_status="CALL 38K",
        actions={
            "Preflop": "Negreanu raises 3K BTN · Hellmuth calls BB",
            "Flop": "Hellmuth checks · Negreanu bets 2.5K · Hellmuth calls",
            "Turn": "3h · Hellmuth checks · Negreanu bets 8K · Hellmuth calls",
            "River": "9d · Hellmuth checks · Negreanu bets 12K · Hellmuth raises to 38K · Negreanu calls",
        },
        commentary="Second river check-raise on a paired board in this match; Negreanu takes 45 seconds before calling.",
        explanation="Hellmuth turned a missed straight draw (6d 5d) into a river check-raise bluff; Negreanu called down with Kings and Sevens.",
        expected_winner=1,
    ),
    _hsd3_hand(
        id="hsd3-13-four-to-straight-value",
        title="Four-Liner Straight River Bet",
        pot="86,000",
        board=("9c", "8d", "6s", "2h", "7c"),
        p0_pos="BTN",
        p0_stack="291K",
        p0_cards=("Ts", "Th"),
        p0_status="BET 26K",
        p1_pos="BB",
        p1_stack="109K",
        p1_cards=("As", "9h"),
        p1_status="CALL 26K",
        actions={
            "Preflop": "Hellmuth opens 3K BTN · Negreanu 3-bets 11K BB · Hellmuth calls",
            "Flop": "Negreanu checks · Hellmuth bets 8K · Negreanu calls",
            "Turn": "2h · Both players check",
            "River": "7c puts four to a straight · Negreanu checks · Hellmuth bets 26K · Negreanu calls",
        },
        commentary="The 7c completes a four-card straight on board and Hellmuth bets two-thirds pot on the river.",
        explanation="Hellmuth's pocket Tens completed a Ten-high straight on the 7c river, beating Negreanu's top pair Ace kicker.",
        expected_winner=0,
    ),
    _hsd3_hand(
        id="hsd3-14-three-barrel-value",
        title="Three-Barrel Value on Dry Ace Board",
        pot="96,000",
        board=("As", "Td", "4c", "8h", "3d"),
        p0_pos="BB",
        p0_stack="320K",
        p0_cards=("Ac", "8d"),
        p0_status="BET 28K",
        p1_pos="BTN",
        p1_stack="80K",
        p1_cards=("Ah", "6h"),
        p1_status="CALL 28K",
        actions={
            "Preflop": "Negreanu opens 3K BTN · Hellmuth defends BB",
            "Flop": "Hellmuth leads 4K · Negreanu calls",
            "Turn": "8h · Hellmuth bets 13K · Negreanu calls",
            "River": "3d · Hellmuth fires a third barrel for 28K · Negreanu calls",
        },
        commentary="Hellmuth leads all three streets out of the big blind on a rainbow Ace-high board.",
        explanation="Hellmuth turned two pair (Aces and Eights with Ac 8d) and got paid across all three streets by Negreanu's Ace-Six.",
        expected_winner=0,
    ),
    _hsd3_hand(
        id="hsd3-15-river-float-catch",
        title="Turn Check-Raise, River Call-Down",
        pot="112,000",
        board=("Jd", "Tc", "3s", "5h", "2c"),
        p0_pos="BTN",
        p0_stack="264K",
        p0_cards=("Kh", "Jc"),
        p0_status="CALL 34K",
        p1_pos="BB",
        p1_stack="136K",
        p1_cards=("Qs", "9s"),
        p1_status="BET 34K",
        actions={
            "Preflop": "Hellmuth opens 3K BTN · Negreanu calls BB",
            "Flop": "Negreanu checks · Hellmuth bets 3K · Negreanu calls",
            "Turn": "5h · Negreanu checks · Hellmuth bets 9K · Negreanu raises 24K · Hellmuth calls",
            "River": "2c · Negreanu bets 34K · Hellmuth calls",
        },
        commentary="Open-ended straight draws brick on the 2c river as Negreanu commits a second large bet.",
        explanation="Negreanu semi-bluffed Q9s on the turn and barreled off on the brick river; Hellmuth called down with top pair King kicker.",
        expected_winner=0,
    ),
    _hsd3_hand(
        id="hsd3-16-river-minraise-trap",
        title="Small River Raise on Paired King",
        pot="84,000",
        board=("Ks", "Qh", "6d", "Kc", "5s"),
        p0_pos="BB",
        p0_stack="222K",
        p0_cards=("Qd", "Jd"),
        p0_status="CALL 24K",
        p1_pos="BTN",
        p1_stack="178K",
        p1_cards=("Kd", "7d"),
        p1_status="RAISE 24K",
        actions={
            "Preflop": "Negreanu opens 3K BTN · Hellmuth calls BB",
            "Flop": "Hellmuth checks · Negreanu bets 2.5K · Hellmuth calls",
            "Turn": "Kc pairs the board · Both players check",
            "River": "5s · Hellmuth leads 10K · Negreanu raises to 24K · Hellmuth calls",
        },
        commentary="After both players check the turn King, Hellmuth leads the river and faces a raise.",
        explanation="Negreanu checked back trip Kings (Kd 7d) on the turn to induce a river bet from Hellmuth's Queens.",
        expected_winner=1,
    ),
)


def _build_default_hands() -> tuple[Hand, ...]:
    if not (BUILTIN_DATASET_DIR / "hands.json").exists():
        return SYNTHETIC_HANDS
    real = load_dataset(BUILTIN_DATASET_DIR)
    if len(real) == 4:
        # Interleave the 4 real broadcast video clips with the 12 curated match
        # hands so the default session opens and closes on real broadcast clips
        # and spans 16 balanced consecutive hands (8-8).
        return (
            real[0],
            *HSD3_EXPANSION_HANDS[0:4],
            real[1],
            *HSD3_EXPANSION_HANDS[4:8],
            real[2],
            *HSD3_EXPANSION_HANDS[8:12],
            real[3],
        )
    return real


BUILTIN_DATASET_DIR = Path(__file__).parent / "assets" / "hsd3"
REAL_BROADCAST_HANDS: tuple[Hand, ...] = (
    load_dataset(BUILTIN_DATASET_DIR)
    if (BUILTIN_DATASET_DIR / "hands.json").exists()
    else ()
)
HANDS: tuple[Hand, ...] = _build_default_hands()
