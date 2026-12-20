"""Whim/Pandemic-v0: Cooperative 2-specialist Pandemic board game environment.

Win by discovering cures for all 4 diseases (blue, yellow, black, red) across a
20-city world map before 5 outbreaks occur, any disease cube supply runs out, or
the player deck is exhausted.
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
    # Blue
    "atl": {"name": "Atlanta", "color": "blue"},
    "nyc": {"name": "New York", "color": "blue"},
    "lon": {"name": "London", "color": "blue"},
    "mad": {"name": "Madrid", "color": "blue"},
    "par": {"name": "Paris", "color": "blue"},
    # Yellow
    "mia": {"name": "Miami", "color": "yellow"},
    "bog": {"name": "Bogota", "color": "yellow"},
    "lim": {"name": "Lima", "color": "yellow"},
    "lag": {"name": "Lagos", "color": "yellow"},
    "kin": {"name": "Kinshasa", "color": "yellow"},
    # Black
    "ist": {"name": "Istanbul", "color": "black"},
    "cai": {"name": "Cairo", "color": "black"},
    "riy": {"name": "Riyadh", "color": "black"},
    "mum": {"name": "Mumbai", "color": "black"},
    "del": {"name": "Delhi", "color": "black"},
    # Red
    "bkk": {"name": "Bangkok", "color": "red"},
    "seo": {"name": "Seoul", "color": "red"},
    "tok": {"name": "Tokyo", "color": "red"},
    "man": {"name": "Manila", "color": "red"},
    "syd": {"name": "Sydney", "color": "red"},
}

CITY_CODES = tuple(CITIES.keys())

RAW_EDGES = (
    # Blue
    ("atl", "nyc"),
    ("atl", "mia"),
    ("nyc", "lon"),
    ("nyc", "mad"),
    ("lon", "par"),
    ("lon", "mad"),
    ("par", "mad"),
    ("par", "ist"),
    # Yellow
    ("mia", "bog"),
    ("bog", "lim"),
    ("bog", "lag"),
    ("lim", "syd"),  # Trans-Pacific
    ("mad", "lag"),
    ("lag", "kin"),
    ("lag", "cai"),
    ("kin", "cai"),
    # Black
    ("ist", "cai"),
    ("ist", "del"),
    ("cai", "riy"),
    ("cai", "mum"),
    ("riy", "mum"),
    ("mum", "del"),
    ("mum", "bkk"),
    ("del", "bkk"),
    ("del", "seo"),
    # Red
    ("bkk", "man"),
    ("bkk", "syd"),
    ("bkk", "seo"),
    ("seo", "tok"),
    ("tok", "man"),
    ("tok", "nyc"),  # Trans-Pacific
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
LIMIT = 36
MAX_OUTBREAKS = 5
STARTING_SUPPLY = 16
HAND_LIMIT = 7
MAX_STATIONS = 4
INFECTION_RATES = (2, 2, 3)
EPIDEMICS = 2
ROLES = ("medic", "scientist")
CURE_COST = {"scientist": 2, "medic": 3}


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
    """2-specialist cooperative Pandemic board game environment."""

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
        self.pos: dict[str, str] = {"medic": "atl", "scientist": "atl"}
        self.hands: dict[str, list[str]] = {"medic": [], "scientist": []}
        self.stations: set[str] = {"atl"}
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
        self.last_note = "Cure all 4 diseases before outbreaks or decks run out."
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

        # Build & shuffle infection deck
        inf_cards = list(CITY_CODES)
        rng.shuffle(inf_cards)
        self.infection_deck = inf_cards
        self.infection_discard = []

        # Initial infections: 2 cities x3 cubes, 2 cities x2 cubes, 2 cities x1 cube
        for count in (3, 3, 2, 2, 1, 1):
            city = self.infection_deck.pop()
            self.infection_discard.append(city)
            col = CITIES[city]["color"]
            self.cubes[city][col] = count
            self.supply[col] -= count

        # Build player city deck & deal 2 cards to each specialist (16 city + 2 Epidemic = 18 cards)
        p_cards = list(CITY_CODES)
        rng.shuffle(p_cards)
        self.hands["medic"] = sorted(p_cards[:2])
        self.hands["scientist"] = sorted(p_cards[2:4])
        remaining = p_cards[4:]

        # Split remaining 14 city cards into EPIDEMICS piles, insert 1 Epidemic per pile
        piles = [list(chunk) for chunk in np.array_split(remaining, EPIDEMICS)]
        stacked: list[str] = []
        for pile in piles:
            pile.append("EPIDEMIC")
            rng.shuffle(pile)
            stacked.extend(pile)
        # pop() draws from end of list
        self.player_deck = list(reversed(stacked))
        self.last_note = "Game start: 6 cities infected. Medic acts first (4 actions)."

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
        # Medic prevents cured disease placement in their current city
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
        # Draw bottom card of infection deck
        bottom_city = self.infection_deck.pop(0)
        self.infection_discard.append(bottom_city)
        col = CITIES[bottom_city]["color"]
        self._add_cubes(bottom_city, col, 3)
        # Intensify: shuffle discard pile and stack on top of draw deck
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

        # 3. Pass turn to other specialist
        self.active_idx = (self.active_idx + 1) % len(ROLES)
        self.actions_left = ACTIONS_PER_TURN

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
            else:
                self.last_note = f"Cannot move {cur.upper()}->{dest.upper()} (not adjacent/station/card)."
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
            other = "scientist" if role == "medic" else "medic"
            if self.pos[other] != cur:
                self.last_note = f"Share requires both specialists in {cur.upper()}."
            else:
                # Prefer transferring an uncured-color card to Scientist (Researcher-style
                # cooperative share when co-located), or current city card if held.
                def _pick_transfer(src_role: str, dst_role: str) -> str | None:
                    src = self.hands[src_role]
                    dst = self.hands[dst_role]
                    if not src:
                        return None
                    dst_counts = {
                        col: sum(1 for c in dst if CITIES[c]["color"] == col)
                        for col in COLORS
                    }
                    src_counts = {
                        col: sum(1 for c in src if CITIES[c]["color"] == col)
                        for col in COLORS
                    }
                    uncured = [c for c in src if not self.cured[CITIES[c]["color"]]]
                    if not uncured:
                        return None
                    dst_need = CURE_COST[dst_role]
                    src_need = CURE_COST[src_role]
                    candidates = [
                        c
                        for c in uncured
                        if dst_counts[CITIES[c]["color"]] < dst_need
                        and not (
                            src_counts[CITIES[c]["color"]] == src_need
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
                    if cur in candidates:
                        return cur
                    return max(
                        candidates,
                        key=lambda c: (dst_counts[CITIES[c]["color"]], c),
                    )

                card = _pick_transfer("medic", "scientist")
                if card is not None:
                    self.hands["medic"].remove(card)
                    self.hands["scientist"].append(card)
                    self.hands["scientist"].sort()
                    self._trim_hand("scientist")
                    self.last_note = f"Medic shared {card.upper()} ({CITIES[card]['color']}) to Scientist."
                else:
                    card = _pick_transfer("scientist", "medic")
                    if card is not None:
                        self.hands["scientist"].remove(card)
                        self.hands["medic"].append(card)
                        self.hands["medic"].sort()
                        self._trim_hand("medic")
                        self.last_note = f"Scientist shared {card.upper()} ({CITIES[card]['color']}) to Medic."
                    else:
                        self.last_note = "No uncured-color cards to share."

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

        # Immediate win check before end-of-turn infections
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
    """Strategic cooperative Pandemic policy used as a reference solver."""
    role = env.active_role
    other = "scientist" if role == "medic" else "medic"
    cur = env.pos[role]
    hand = env.hands[role]
    need = CURE_COST[role]

    # 1. If we can cure right now at a station, do it immediately!
    if cur in env.stations:
        for col in COLORS:
            if (
                not env.cured[col]
                and sum(1 for c in hand if CITIES[c]["color"] == col) >= need
            ):
                return f"cure_{col}"

    # 2. If we have enough cards to cure an uncured color, head to nearest station!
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

    # 3. Opportunistic card share if both specialists are already in the same city
    # and Medic holds an uncured-color card Scientist still needs for a cure
    if env.pos[other] == cur:
        s_need = CURE_COST["scientist"]
        s_counts = {
            col: sum(1 for c in env.hands["scientist"] if CITIES[c]["color"] == col)
            for col in COLORS
        }
        m_needed = [
            c
            for c in env.hands["medic"]
            if not env.cured[CITIES[c]["color"]]
            and s_counts[CITIES[c]["color"]] < s_need
        ]
        if m_needed and len(env.hands["scientist"]) < HAND_LIMIT:
            return "share"

    # 4. Emergency outbreak prevention: if current city has 3 cubes (or 2+ for Medic), treat!
    cur_max = max(env.cubes[cur].values())
    if cur_max >= 3 or (role == "medic" and cur_max >= 2):
        return "treat"

    # 5. Medic prioritizes rushing to 3-cube hot cities to prevent outbreaks
    hot_cities = [c for c in CITY_CODES if max(env.cubes[c].values()) >= 3]
    if hot_cities and (role == "medic" or env.outbreaks >= MAX_OUTBREAKS - 2):
        target = min(
            hot_cities,
            key=lambda c: len(shortest_path(cur, c, env.stations)),
        )
        path = shortest_path(cur, target, env.stations)
        if path:
            return f"move_{path[0]}"

    # 6. Coordinate card sharing at Scientist's station (or Atlanta):
    # if Medic holds uncured cards that let Scientist cure a disease, rendezvous!
    s_need = CURE_COST["scientist"]
    need_share = False
    for col in COLORS:
        if env.cured[col]:
            continue
        s_cnt = sum(1 for c in env.hands["scientist"] if CITIES[c]["color"] == col)
        m_cnt = sum(1 for c in env.hands["medic"] if CITIES[c]["color"] == col)
        if s_cnt < s_need and s_cnt + m_cnt >= s_need and m_cnt > 0:
            need_share = True
            break
    if need_share and len(env.hands["scientist"]) < HAND_LIMIT:
        meet = env.pos["scientist"] if env.pos["scientist"] in env.stations else "atl"
        if cur != meet:
            path = shortest_path(cur, meet, env.stations)
            if path:
                return f"move_{path[0]}"
        elif env.pos[other] == meet:
            return "share"

    # 7. Treat any 2-cube cities (Medic) or return Scientist toward Atlanta/station
    warm_cities = [c for c in CITY_CODES if max(env.cubes[c].values()) >= 2]
    if role == "medic" and warm_cities:
        target = min(
            warm_cities, key=lambda c: len(shortest_path(cur, c, env.stations))
        )
        path = shortest_path(cur, target, env.stations)
        if path:
            return f"move_{path[0]}"

    if cur not in env.stations and role == "scientist":
        best_station = min(
            env.stations, key=lambda s: len(shortest_path(cur, s, env.stations))
        )
        path = shortest_path(cur, best_station, env.stations)
        if path:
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
