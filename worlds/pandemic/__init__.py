"""Whim/Pandemic-v0: Full 48-city, 3-specialist cooperative Pandemic board game.

Win by discovering cures for all 4 diseases (blue, yellow, black, red) across the
authentic 48-city world map before 8 outbreaks occur, any disease cube supply (24)
runs out, or the player deck (with 4 Epidemics) is exhausted.
"""

from __future__ import annotations

from collections import deque
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from worlds.pandemic.render import HEIGHT, WIDTH, render_board

COLORS = ("blue", "yellow", "black", "red")

CITIES: dict[str, dict[str, str]] = {
    # Blue (12)
    "sfo": {"name": "San Francisco", "color": "blue"},
    "chi": {"name": "Chicago", "color": "blue"},
    "atl": {"name": "Atlanta", "color": "blue"},
    "mtl": {"name": "Montreal", "color": "blue"},
    "nyc": {"name": "New York", "color": "blue"},
    "was": {"name": "Washington", "color": "blue"},
    "lon": {"name": "London", "color": "blue"},
    "mad": {"name": "Madrid", "color": "blue"},
    "par": {"name": "Paris", "color": "blue"},
    "ess": {"name": "Essen", "color": "blue"},
    "mil": {"name": "Milan", "color": "blue"},
    "led": {"name": "St. Petersburg", "color": "blue"},
    # Yellow (12)
    "lax": {"name": "Los Angeles", "color": "yellow"},
    "mex": {"name": "Mexico City", "color": "yellow"},
    "mia": {"name": "Miami", "color": "yellow"},
    "bog": {"name": "Bogota", "color": "yellow"},
    "lim": {"name": "Lima", "color": "yellow"},
    "scl": {"name": "Santiago", "color": "yellow"},
    "bue": {"name": "Buenos Aires", "color": "yellow"},
    "sao": {"name": "Sao Paulo", "color": "yellow"},
    "lag": {"name": "Lagos", "color": "yellow"},
    "kin": {"name": "Kinshasa", "color": "yellow"},
    "jnb": {"name": "Johannesburg", "color": "yellow"},
    "krt": {"name": "Khartoum", "color": "yellow"},
    # Black (12)
    "alg": {"name": "Algiers", "color": "black"},
    "ist": {"name": "Istanbul", "color": "black"},
    "mow": {"name": "Moscow", "color": "black"},
    "cai": {"name": "Cairo", "color": "black"},
    "bgd": {"name": "Baghdad", "color": "black"},
    "thr": {"name": "Tehran", "color": "black"},
    "riy": {"name": "Riyadh", "color": "black"},
    "khi": {"name": "Karachi", "color": "black"},
    "del": {"name": "Delhi", "color": "black"},
    "mum": {"name": "Mumbai", "color": "black"},
    "maa": {"name": "Chennai", "color": "black"},
    "ccu": {"name": "Kolkata", "color": "black"},
    # Red (12)
    "pek": {"name": "Beijing", "color": "red"},
    "seo": {"name": "Seoul", "color": "red"},
    "sha": {"name": "Shanghai", "color": "red"},
    "tok": {"name": "Tokyo", "color": "red"},
    "osa": {"name": "Osaka", "color": "red"},
    "tpe": {"name": "Taipei", "color": "red"},
    "hkg": {"name": "Hong Kong", "color": "red"},
    "bkk": {"name": "Bangkok", "color": "red"},
    "sgn": {"name": "Ho Chi Minh City", "color": "red"},
    "jkt": {"name": "Jakarta", "color": "red"},
    "man": {"name": "Manila", "color": "red"},
    "syd": {"name": "Sydney", "color": "red"},
}

CITY_CODES = tuple(CITIES.keys())

# Authentic 48-city Pandemic board connectivity (93 undirected links)
RAW_EDGES = (
    # Blue
    ("sfo", "chi"),
    ("sfo", "lax"),
    ("sfo", "tok"),  # Trans-Pacific
    ("sfo", "man"),  # Trans-Pacific
    ("chi", "atl"),
    ("chi", "mtl"),
    ("chi", "lax"),
    ("chi", "mex"),
    ("atl", "was"),
    ("atl", "mia"),
    ("mtl", "nyc"),
    ("mtl", "was"),
    ("nyc", "was"),
    ("nyc", "lon"),
    ("nyc", "mad"),
    ("was", "mia"),
    ("lon", "mad"),
    ("lon", "par"),
    ("lon", "ess"),
    ("mad", "par"),
    ("mad", "alg"),
    ("mad", "sao"),
    ("par", "ess"),
    ("par", "mil"),
    ("par", "alg"),
    ("ess", "mil"),
    ("ess", "led"),
    ("mil", "ist"),
    ("led", "ist"),
    ("led", "mow"),
    # Yellow
    ("lax", "mex"),
    ("lax", "syd"),  # Trans-Pacific
    ("mex", "mia"),
    ("mex", "bog"),
    ("mex", "lim"),
    ("mia", "bog"),
    ("bog", "lim"),
    ("bog", "bue"),
    ("bog", "sao"),
    ("lim", "scl"),
    ("bue", "sao"),
    ("sao", "lag"),
    ("lag", "kin"),
    ("lag", "krt"),
    ("kin", "jnb"),
    ("kin", "krt"),
    ("jnb", "krt"),
    ("krt", "cai"),
    # Black
    ("alg", "ist"),
    ("alg", "cai"),
    ("ist", "mow"),
    ("ist", "cai"),
    ("ist", "bgd"),
    ("mow", "thr"),
    ("cai", "bgd"),
    ("cai", "riy"),
    ("bgd", "thr"),
    ("bgd", "riy"),
    ("bgd", "khi"),
    ("thr", "khi"),
    ("thr", "del"),
    ("riy", "khi"),
    ("khi", "del"),
    ("khi", "mum"),
    ("del", "mum"),
    ("del", "maa"),
    ("del", "ccu"),
    ("mum", "maa"),
    ("maa", "ccu"),
    ("maa", "bkk"),
    ("maa", "jkt"),
    ("ccu", "bkk"),
    ("ccu", "hkg"),
    # Red
    ("pek", "seo"),
    ("pek", "sha"),
    ("seo", "sha"),
    ("seo", "tok"),
    ("sha", "tok"),
    ("sha", "tpe"),
    ("sha", "hkg"),
    ("tok", "osa"),
    ("osa", "tpe"),
    ("tpe", "hkg"),
    ("tpe", "man"),
    ("hkg", "bkk"),
    ("hkg", "sgn"),
    ("hkg", "man"),
    ("bkk", "sgn"),
    ("bkk", "jkt"),
    ("sgn", "jkt"),
    ("sgn", "man"),
    ("jkt", "syd"),
    ("man", "syd"),
)

ADJ: dict[str, tuple[str, ...]] = {}
for _c in CITY_CODES:
    ADJ[_c] = tuple(
        sorted(b if a == _c else a for a, b in RAW_EDGES if a == _c or b == _c)
    )

MOVES: tuple[str, ...] = tuple(f"move_{c}" for c in CITY_CODES) + (
    "treat",
    "build",
    "share",
    "cure_blue",
    "cure_yellow",
    "cure_black",
    "cure_red",
    "pass",
)

ACTIONS_PER_TURN = 4
LIMIT = 84  # 21 turns x 4 actions (player deck holds 39 city + 4 Epidemic = 43 cards)
MAX_OUTBREAKS = 8
STARTING_SUPPLY = 24
HAND_LIMIT = 7
MAX_STATIONS = 6
STARTING_STATIONS = ("atl", "ist", "hkg")
INFECTION_RATES = (2, 2, 2, 3, 3, 4, 4)
EPIDEMICS = 4
ROLES = ("medic", "scientist", "researcher")
CURE_COST = {"scientist": 3, "medic": 4, "researcher": 4}
STARTING_HAND_SIZE = 3


def shortest_path(
    start: str,
    goal: str,
    stations: set[str],
) -> list[str]:
    """Return shortest sequence of cities from start (excluded) to goal using Drive + Shuttle."""
    if start == goal:
        return []
    q: deque[tuple[str, list[str]]] = deque([(start, [])])
    seen = {start}
    while q:
        cur, path = q.popleft()
        nbrs = list(ADJ[cur])
        if cur in stations:
            nbrs.extend(s for s in stations if s != cur)
        for nxt in nbrs:
            if nxt in seen:
                continue
            new_path = path + [nxt]
            if nxt == goal:
                return new_path
            seen.add(nxt)
            q.append((nxt, new_path))
    return []


class Pandemic(gym.Env):
    """3-specialist cooperative Pandemic board game on the full 48-city world map."""

    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": ["rgb_array"]}

    def __init__(self, render_mode: str = "rgb_array"):
        super().__init__()
        self.render_mode = render_mode
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), np.uint8)
        self.action_space = spaces.Discrete(len(MOVES))
        self._ready = False
        self.done = False
        self.steps = 0
        self._init_empty_state()

    def _init_empty_state(self) -> None:
        self.pos: dict[str, str] = {r: "atl" for r in ROLES}
        self.hands: dict[str, list[str]] = {r: [] for r in ROLES}
        self.stations: set[str] = set(STARTING_STATIONS)
        self.cubes: dict[str, dict[str, int]] = {
            c: {col: 0 for col in COLORS} for c in CITY_CODES
        }
        self.supply: dict[str, int] = {col: STARTING_SUPPLY for col in COLORS}
        self.cured: dict[str, bool] = {col: False for col in COLORS}
        self.outbreaks = 0
        self.rate_idx = 0
        self.active_idx = 0
        self.actions_left = ACTIONS_PER_TURN
        self.player_deck: list[str] = []
        self.infection_deck: list[str] = []
        self.infection_discard: list[str] = []
        self.last_note = "Cure all 4 diseases before 8 outbreaks or decks run out."
        self.steps = 0
        self.done = False
        self.loss_reason: str | None = None

    @property
    def active_role(self) -> str:
        return ROLES[self.active_idx]

    @property
    def infection_rate(self) -> int:
        return INFECTION_RATES[min(self.rate_idx, len(INFECTION_RATES) - 1)]

    def _reset_state(self, rng: np.random.Generator) -> None:
        self._init_empty_state()

        # Build & shuffle 48-card infection deck
        inf_cards = list(CITY_CODES)
        rng.shuffle(inf_cards)
        self.infection_deck = inf_cards
        self.infection_discard = []

        # Authentic Pandemic setup: 3 cities x3 cubes, 3 cities x2 cubes, 3 cities x1 cube
        for count in (3, 3, 3, 2, 2, 2, 1, 1, 1):
            city = self.infection_deck.pop()
            self.infection_discard.append(city)
            col = CITIES[city]["color"]
            self.cubes[city][col] = count
            self.supply[col] -= count

        # Deal 3 starting cards to each of the 3 specialists (39 remaining + 5 Epidemics = 44)
        p_cards = list(CITY_CODES)
        rng.shuffle(p_cards)
        offset = 0
        for role in ROLES:
            self.hands[role] = sorted(p_cards[offset : offset + STARTING_HAND_SIZE])
            offset += STARTING_HAND_SIZE
        remaining = p_cards[offset:]

        # Split remaining 39 city cards into 5 piles, insert 1 Epidemic per pile
        piles = [list(chunk) for chunk in np.array_split(remaining, EPIDEMICS)]
        stacked: list[str] = []
        for pile in piles:
            pile.append("EPIDEMIC")
            rng.shuffle(pile)
            stacked.extend(pile)
        self.player_deck = list(reversed(stacked))
        self.last_note = (
            f"Game start: 9 cities infected, {EPIDEMICS} Epidemics in deck. Medic acts first."
        )

    def _state_dict(self) -> dict:
        return {
            "active_role": self.active_role,
            "actions_left": self.actions_left,
            "steps": self.steps,
            "limit": LIMIT,
            "outbreaks": self.outbreaks,
            "max_outbreaks": MAX_OUTBREAKS,
            "infection_rate": self.infection_rate,
            "player_deck_left": len(self.player_deck),
            "cured": dict(self.cured),
            "supply": dict(self.supply),
            "stations": sorted(self.stations),
            "cities": CITIES,
            "adj": ADJ,
            "cubes": {c: dict(v) for c, v in self.cubes.items()},
            "pos": dict(self.pos),
            "hands": {r: list(h) for r, h in self.hands.items()},
            "infection_discard": list(self.infection_discard),
            "last_note": self.last_note,
        }

    def _frame(self) -> np.ndarray:
        return render_board(self._state_dict())

    def render(self) -> np.ndarray:
        return self._frame()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._ready = True
        self._reset_state(self.np_random)
        return self._frame(), {
            "moves": list(MOVES),
            "success": False,
            "reason": "",
            "cured": dict(self.cured),
            "outbreaks": self.outbreaks,
        }

    def _medic_auto_clear(self) -> None:
        """Medic automatically clears any cured disease cubes in their current city."""
        city = self.pos["medic"]
        for col in COLORS:
            if self.cured[col] and self.cubes[city][col] > 0:
                self.supply[col] += self.cubes[city][col]
                self.cubes[city][col] = 0

    def _add_cubes(self, city: str, color: str, amount: int) -> None:
        """Add disease cubes to city, triggering chain-reaction outbreaks on overflow (>3)."""
        if self.loss_reason is not None:
            return
        if self.cured[color] and self.pos["medic"] == city:
            return
        outbroken: set[str] = set()
        queue: deque[tuple[str, int]] = deque([(city, amount)])
        while queue:
            cur, amt = queue.popleft()
            if self.cured[color] and self.pos["medic"] == cur:
                continue
            existing = self.cubes[cur][color]
            if existing + amt <= 3:
                if self.supply[color] < amt:
                    self.supply[color] = 0
                    self.loss_reason = f"ran out of {color} disease cubes"
                    return
                self.cubes[cur][color] = existing + amt
                self.supply[color] -= amt
            else:
                need = 3 - existing
                if need > 0:
                    if self.supply[color] < need:
                        self.supply[color] = 0
                        self.loss_reason = f"ran out of {color} disease cubes"
                        return
                    self.cubes[cur][color] = 3
                    self.supply[color] -= need
                if cur not in outbroken:
                    outbroken.add(cur)
                    self.outbreaks += 1
                    if self.outbreaks >= MAX_OUTBREAKS:
                        self.loss_reason = f"reached {MAX_OUTBREAKS} outbreaks"
                        return
                    for nbr in ADJ[cur]:
                        if nbr not in outbroken:
                            queue.append((nbr, 1))

    def _trim_hand(self, role: str) -> None:
        """Enforce HAND_LIMIT by dropping the least-needed card (cured color first, else rarest)."""
        hand = self.hands[role]
        while len(hand) > HAND_LIMIT:
            counts = {
                col: sum(1 for c in hand if CITIES[c]["color"] == col) for col in COLORS
            }
            drop = min(
                hand,
                key=lambda c: (
                    0 if self.cured[CITIES[c]["color"]] else 1,
                    counts[CITIES[c]["color"]],
                    c,
                ),
            )
            hand.remove(drop)

    def _resolve_epidemic(self) -> str:
        self.rate_idx = min(self.rate_idx + 1, len(INFECTION_RATES) - 1)
        if not self.infection_deck:
            return "EPIDEMIC! (infection deck empty)"
        bottom_city = self.infection_deck.pop(0)
        self.infection_discard.append(bottom_city)
        col = CITIES[bottom_city]["color"]
        self._add_cubes(bottom_city, col, 3)
        reshuffled = list(self.infection_discard)
        self.np_random.shuffle(reshuffled)
        self.infection_deck.extend(reshuffled)
        self.infection_discard = []
        return f"EPIDEMIC in {bottom_city.upper()} (+3 {col})!"

    def _end_turn(self) -> None:
        role = self.active_role
        notes: list[str] = []

        # 1. Draw 2 player cards
        for _ in range(2):
            if not self.player_deck:
                self.loss_reason = "player deck exhausted"
                return
            card = self.player_deck.pop()
            if card == "EPIDEMIC":
                notes.append(self._resolve_epidemic())
                if self.loss_reason is not None:
                    return
            else:
                self.hands[role].append(card)
                self.hands[role].sort()
        self._trim_hand(role)

        # 2. Infect cities according to infection_rate
        infected: list[str] = []
        for _ in range(self.infection_rate):
            if not self.infection_deck:
                break
            city = self.infection_deck.pop()
            self.infection_discard.append(city)
            col = CITIES[city]["color"]
            self._add_cubes(city, col, 1)
            infected.append(city.upper())
            if self.loss_reason is not None:
                return

        if infected:
            notes.append(f"Infected {', '.join(infected)}")
        if notes:
            self.last_note = " | ".join(notes)

        # 3. Rotate to next specialist
        self.active_idx = (self.active_idx + 1) % len(ROLES)
        self.actions_left = ACTIONS_PER_TURN

    def _pick_transfer(self, src_role: str, dst_role: str) -> str | None:
        """Pick best eligible uncured card to share from src_role to dst_role.

        Authentic Pandemic rule: Researcher can give ANY card in their hand;
        Medic and Scientist can only give the card matching their current city.
        """
        cur = self.pos[src_role]
        if self.pos[dst_role] != cur:
            return None
        src = self.hands[src_role]
        dst = self.hands[dst_role]
        if not src:
            return None
        if src_role == "researcher":
            eligible = list(src)
        elif cur in src:
            eligible = [cur]
        else:
            return None

        dst_counts = {
            col: sum(1 for c in dst if CITIES[c]["color"] == col) for col in COLORS
        }
        src_counts = {
            col: sum(1 for c in src if CITIES[c]["color"] == col) for col in COLORS
        }
        uncured = [c for c in eligible if not self.cured[CITIES[c]["color"]]]
        if not uncured:
            return None
        dst_need = CURE_COST[dst_role]
        src_need = CURE_COST[src_role]
        candidates = [
            c
            for c in uncured
            if dst_counts[CITIES[c]["color"]] < dst_need
            and not (
                src_counts[CITIES[c]["color"]] >= src_need
                and dst_counts[CITIES[c]["color"]] + 1 < dst_need
            )
        ]
        if len(dst) >= HAND_LIMIT and not any(
            self.cured[CITIES[c]["color"]] for c in dst
        ):
            min_existing = min(dst_counts[CITIES[c]["color"]] for c in dst)
            candidates = [
                c
                for c in candidates
                if dst_counts[CITIES[c]["color"]] + 1 > min_existing
            ]
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda c: (dst_counts[CITIES[c]["color"]], c == cur, c),
        )

    def _find_share_pair(self, active_role: str) -> tuple[str, str, str] | None:
        """Find best (src, dst, card) transfer involving active_role in their current city."""
        cur = self.pos[active_role]
        co_located = [r for r in ROLES if r != active_role and self.pos[r] == cur]
        if not co_located:
            return None
        # Prioritize feeding Scientist first (4-card cure), then giving from Researcher, then others
        pairs: list[tuple[str, str]] = []
        if "scientist" in co_located:
            pairs.append((active_role, "scientist"))
        if active_role == "scientist":
            for r in ("researcher", "medic"):
                if r in co_located:
                    pairs.append((r, "scientist"))
        for r in co_located:
            if (active_role, r) not in pairs:
                pairs.append((active_role, r))
            if (r, active_role) not in pairs:
                pairs.append((r, active_role))

        for src, dst in pairs:
            card = self._pick_transfer(src, dst)
            if card is not None:
                return src, dst, card
        return None

    def _apply_action(self, move: str) -> None:
        role = self.active_role
        cur = self.pos[role]
        hand = self.hands[role]

        if move.startswith("move_"):
            dest = move[5:]
            if dest == cur:
                self.last_note = f"{role.title()} already in {cur.upper()}."
            elif dest in ADJ[cur]:
                self.pos[role] = dest
                self.last_note = f"{role.title()} drove {cur.upper()}->{dest.upper()}."
            elif cur in self.stations and dest in self.stations:
                self.pos[role] = dest
                self.last_note = (
                    f"{role.title()} shuttled {cur.upper()}->{dest.upper()}."
                )
            elif dest in hand:
                hand.remove(dest)
                self.pos[role] = dest
                self.last_note = f"{role.title()} direct-flew to {dest.upper()}."
            elif cur in hand:
                hand.remove(cur)
                self.pos[role] = dest
                self.last_note = (
                    f"{role.title()} charter-flew {cur.upper()}->{dest.upper()}."
                )
            else:
                self.last_note = f"Cannot move {cur.upper()}->{dest.upper()}."
            if role == "medic":
                self._medic_auto_clear()

        elif move == "treat":
            city_cubes = self.cubes[cur]
            best_col = max(COLORS, key=lambda c: city_cubes[c])
            n = city_cubes[best_col]
            if n <= 0:
                self.last_note = f"No cubes to treat in {cur.upper()}."
            else:
                removed = n if (role == "medic" or self.cured[best_col]) else 1
                city_cubes[best_col] -= removed
                self.supply[best_col] += removed
                self.last_note = (
                    f"{role.title()} treated {removed} {best_col} in {cur.upper()}."
                )

        elif move == "build":
            if cur in self.stations:
                self.last_note = f"{cur.upper()} already has a station."
            elif len(self.stations) >= MAX_STATIONS:
                self.last_note = f"Max {MAX_STATIONS} research stations reached."
            elif cur not in hand:
                self.last_note = f"Need {cur.upper()} card to build station."
            else:
                hand.remove(cur)
                self.stations.add(cur)
                self.last_note = (
                    f"{role.title()} built Research Station in {cur.upper()}."
                )

        elif move == "share":
            found = self._find_share_pair(role)
            if found is None:
                self.last_note = f"No valid card share in {cur.upper()}."
            else:
                src, dst, card = found
                self.hands[src].remove(card)
                self.hands[dst].append(card)
                self.hands[dst].sort()
                self._trim_hand(dst)
                self.last_note = (
                    f"{src.title()} shared {card.upper()} ({CITIES[card]['color']}) to {dst.title()}."
                )

        elif move.startswith("cure_"):
            col = move[5:]
            need = CURE_COST[role]
            matching = [c for c in hand if CITIES[c]["color"] == col]
            if self.cured[col]:
                self.last_note = f"{col.title()} is already cured."
            elif cur not in self.stations:
                self.last_note = f"Must be at a Research Station to cure {col}."
            elif len(matching) < need:
                self.last_note = (
                    f"{role.title()} needs {need} {col} cards (has {len(matching)})."
                )
            else:
                for c in matching[:need]:
                    hand.remove(c)
                self.cured[col] = True
                self._medic_auto_clear()
                self.last_note = f"{role.title()} CURED {col.upper()}!"

        elif move == "pass":
            self.last_note = f"{role.title()} passed in {cur.upper()}."

    def step(self, action: int):
        if not self._ready:
            raise RuntimeError("Call reset() before step().")
        if self.done:
            raise RuntimeError("Episode has ended; call reset().")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}")

        move = MOVES[int(action)]
        self.steps += 1
        self._apply_action(move)

        if all(self.cured.values()):
            self.done = True
            self.last_note = "VICTORY: All 4 diseases cured!"
            return (
                self._frame(),
                1.0,
                True,
                False,
                {
                    "move": move,
                    "steps": self.steps,
                    "success": True,
                    "reason": "all 4 diseases cured",
                    "cured": dict(self.cured),
                    "outbreaks": self.outbreaks,
                },
            )

        self.actions_left -= 1
        if self.actions_left <= 0:
            self._end_turn()

        if self.loss_reason is not None:
            self.done = True
            self.last_note = f"DEFEAT: {self.loss_reason}."
            return (
                self._frame(),
                -1.0,
                True,
                False,
                {
                    "move": move,
                    "steps": self.steps,
                    "success": False,
                    "reason": self.loss_reason,
                    "cured": dict(self.cured),
                    "outbreaks": self.outbreaks,
                },
            )

        if self.steps >= LIMIT:
            self.done = True
            return (
                self._frame(),
                0.0,
                False,
                True,
                {
                    "move": move,
                    "steps": self.steps,
                    "success": False,
                    "reason": f"out of time after {LIMIT} actions",
                    "cured": dict(self.cured),
                    "outbreaks": self.outbreaks,
                },
            )

        return (
            self._frame(),
            0.0,
            False,
            False,
            {
                "move": move,
                "steps": self.steps,
                "success": False,
                "reason": self.last_note,
                "cured": dict(self.cured),
                "outbreaks": self.outbreaks,
            },
        )


def _choose_action(env: Pandemic) -> str:
    """Cooperative 3-specialist reference policy for 48-city Pandemic."""
    role = env.active_role
    cur = env.pos[role]
    hand = env.hands[role]
    need = CURE_COST[role]

    # 1. Cure immediately if at a station with enough cards
    if cur in env.stations:
        for col in COLORS:
            if (
                not env.cured[col]
                and sum(1 for c in hand if CITIES[c]["color"] == col) >= need
            ):
                return f"cure_{col}"

    # 2. If holding enough cards to cure an uncured color, head to nearest station
    for col in COLORS:
        if (
            not env.cured[col]
            and sum(1 for c in hand if CITIES[c]["color"] == col) >= need
        ):
            best_station = min(
                env.stations,
                key=lambda s: len(shortest_path(cur, s, env.stations)),
            )
            path = shortest_path(cur, best_station, env.stations)
            if path:
                return f"move_{path[0]}"

    # 3. Opportunistic share when co-located with Scientist (or Researcher -> Scientist)
    share = env._find_share_pair(role)
    if share is not None:
        src, dst, _ = share
        if dst == "scientist" and len(env.hands["scientist"]) < HAND_LIMIT:
            return "share"
        if src == "researcher" and len(env.hands[dst]) < HAND_LIMIT:
            return "share"

    # 4. Emergency local treatment (3 cubes for anyone, 2+ for Medic, or 2+ in hot discard)
    cur_max = max(env.cubes[cur].values())
    if (
        cur_max >= 3
        or (role == "medic" and cur_max >= 2)
        or (cur_max >= 2 and cur in env.infection_discard)
    ):
        return "treat"

    # 5. Urgent 3-cube fires (weighted by adjacent 3-cube cluster risk)
    hot_cities = [c for c in CITY_CODES if max(env.cubes[c].values()) >= 3]
    if hot_cities:
        def _hot_key(c: str) -> tuple[int, int]:
            d = len(shortest_path(cur, c, env.stations))
            cluster = sum(1 for n in ADJ[c] if max(env.cubes[n].values()) >= 3)
            return (d - cluster * 2, d)

        target = min(hot_cities, key=_hot_key)
        path = shortest_path(cur, target, env.stations)
        if path and (role == "medic" or len(path) <= 3 or env.outbreaks >= MAX_OUTBREAKS - 3):
            return f"move_{path[0]}"

    # 6. Researcher prioritizes delivering uncured cards to Scientist
    if role == "researcher":
        r_uncured = [c for c in hand if not env.cured[CITIES[c]["color"]]]
        if r_uncured and len(env.hands["scientist"]) < HAND_LIMIT:
            s_city = env.pos["scientist"]
            if cur != s_city:
                path = shortest_path(cur, s_city, env.stations)
                if path:
                    return f"move_{path[0]}"
            elif env._pick_transfer("researcher", "scientist") is not None:
                return "share"

    # 7. Scientist stays near Research Stations or meets Researcher if close
    if role == "scientist":
        r_hand = env.hands["researcher"]
        helpful = any(not env.cured[CITIES[c]["color"]] for c in r_hand)
        if helpful and len(hand) < HAND_LIMIT and env.pos["researcher"] != cur:
            path = shortest_path(cur, env.pos["researcher"], env.stations)
            if path and len(path) <= 3:
                return f"move_{path[0]}"
        if cur not in env.stations:
            best_station = min(
                env.stations, key=lambda s: len(shortest_path(cur, s, env.stations))
            )
            path = shortest_path(cur, best_station, env.stations)
            if path:
                return f"move_{path[0]}"

    # 8. Clear 2-cube cities proactively (Medic anywhere, others within 3 hops)
    warm_cities = [c for c in CITY_CODES if max(env.cubes[c].values()) >= 2]
    if warm_cities:
        target = min(
            warm_cities, key=lambda c: len(shortest_path(cur, c, env.stations))
        )
        path = shortest_path(cur, target, env.stations)
        if path and (role == "medic" or len(path) <= 3):
            return f"move_{path[0]}"

    if max(env.cubes[cur].values()) > 0:
        return "treat"
    return "pass"


def solve(env: Pandemic) -> list[str]:
    """Run the reference cooperative Pandemic solver until the episode ends."""
    plan: list[str] = []
    while not env.done:
        move = _choose_action(env)
        plan.append(move)
        env.step(MOVES.index(move))
    return plan
