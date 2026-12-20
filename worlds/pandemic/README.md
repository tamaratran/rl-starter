# Pandemic (`Whim/Pandemic-v0`)

Cooperative 2-specialist **Pandemic** board game environment across a 20-city world map and 4 diseases (`blue`, `yellow`, `black`, `red`).

## Rules

- **Goal:** Discover cures for all 4 diseases within 36 actions (9 turns) before 5 outbreaks occur, any disease runs out of its 16 cubes, or the player deck is exhausted.
- **Specialists (alternating 4 actions per turn):**
  - **Medic (`M`):** `treat` removes **all** cubes of the highest-cube color in their city, and automatically clears cured disease cubes on entry. Needs **3** matching cards at a Research Station to discover a cure.
  - **Scientist (`S`):** `treat` removes 1 cube (or all if cured). Needs only **2** matching cards at a Research Station to discover a cure.
- **Actions (28 discrete moves):**
  - `move_<city>` (20 city codes): Drive/Ferry to an adjacent city, Shuttle Flight between Research Stations, or Direct Flight by discarding that city's card.
  - `treat`: Treat the highest-cube disease in the active specialist's current city.
  - `build`: Discard the current city's card to build a Research Station (max 4; Atlanta starts with one).
  - `share`: When both specialists occupy the same city, transfer an uncured-color card to the specialist who needs it most.
  - `cure_blue`, `cure_yellow`, `cure_black`, `cure_red`: Discover a cure at any Research Station.
  - `pass`: Spend 1 action waiting.
- **End-of-turn pressure:** Draw 2 Player Cards (triggering **Epidemic** cards immediately: increase infection rate, infect the bottom city with 3 cubes, shuffle the infection discard pile back onto the top of the infection deck), then infect `infection_rate` cities. Adding a 4th cube to any city triggers a chain-reaction **outbreak** into every adjacent city.

## Benchmark

```sh
uv run --extra bench python -m worlds.bench claude-code:claude-sonnet-5-5 --env pandemic
```
