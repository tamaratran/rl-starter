# Whim/Pandemic-v0

A full-scale **48-city, 3-specialist cooperative Pandemic board game** environment.

## Rules

- **Map**: All 48 authentic Pandemic cities (12 Blue, 12 Yellow, 12 Black, 12 Red) with 93 links including the 3 trans-Pacific routes (`SFO↔TOK`, `SFO↔MAN`, `LAX↔SYD`) and 3 global CDC Research Station hubs (`ATL`, `IST`, `HKG`; max 6 stations).
- **Specialists** (4 actions per turn, rotating `Medic → Scientist → Researcher`):
  - **Medic `[M]`**: `treat` removes all cubes of the highest-cube color in their city and auto-clears cured disease cubes on entry; cures with **4** matching cards.
  - **Scientist `[S]`**: cures with **3** matching cards at a Research Station.
  - **Researcher `[R]`**: can `share` **any** card in their hand when co-located with a teammate (Medic and Scientist can only `share` the card matching their current city); cures with **4** matching cards.
- **Movement**: `move_<city>` drives along an adjacent edge, shuttles between Research Stations, direct-flies (discarding `<city>`), or charter-flies (discarding current city card).
- **End-of-turn deck & Epidemics**: Draw 2 player cards from a 43-card deck containing **4 Epidemic cards** (increasing infection rate `2→2→2→3→3→4→4`, infecting the bottom city with 3 cubes, and reshuffling the hot discard pile back on top), then infect cities at the current infection rate.
- **Win**: Cure all 4 diseases.
- **Lose**: Reach **8 outbreaks** (chain reactions on 4th cube), exhaust any color's **24-cube** supply, or exhaust the player deck (`84` actions max).

## Benchmark

```sh
uv run --extra bench python -m worlds.bench <provider:model> --env pandemic
```
