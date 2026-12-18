# Maze, Shuffle, Keysound, Poker Showdown, Dockyard3D, Concert3D, Rubik, Grocery3D, Store, HotelRoom, Labyrinth, Spacewalk3D, Cups and EyeRead

Six models on the environments that do not fit the one-image benchmark. The table is [results.md](results.md); each `<model>.jsonl` has one graded attempt per line with its verdict, tokens and cost.

![Score against cost per attempt](pareto.svg)

```sh
uv run --frozen --all-extras python -m worlds.bench.extra anthropic:claude-opus-5-5 --take ~/takes/phone
uv run --frozen --all-extras python -m worlds.bench.extra     # rewrite results.md from the saved runs
```

Replies are saved by exact request, so repeating a command regrades the saved replies without an API key. Keysound needs `--take`, a folder built by `python -m worlds.keysound.public` from the public recordings; it is skipped without one.

## What each model is sent

| Environment | Attempts | Input | Answer |
|---|---:|---|---|
| Maze | 12 | The drawing as text, at four sizes from 672 to 401,802 characters, seeds 0 to 2 | The walk as U/D/L/R letters |
| Shuffle | 20 | Every frame as its own picture, for 3 cards and 5 swaps (18 frames) and 5 cards and 20 swaps (63 frames), seeds 0 to 9 | One place number |
| Keysound | 2 | Spectrogram pictures: 18 of labelled practice typing, then 4 of the 70 keys to name | The keys, scored by the share recovered |
| Dockyard3D | 9 | The 640x360 cab picture (windshield and four mirrors) before each command, plus the commands sent so far. No coordinates. Three starts, seeds 0 to 2 | One drive command per call, up to 36 calls of up to 4,096 tokens |
| Concert3D | 6 | The 640x360 eye-level picture before each command, what the friend is wearing, the seconds left, how many people it has walked into, and the commands sent so far. No map or coordinates. Seeds 0 to 5 | One turn-and-walk command per call, up to 40 calls of up to 16,384 tokens |
| Rubik | 9 | The 720x400 picture of the cube from both sides before each call, and the turns sent so far. Never the scramble. 3x3x3 mixed by 8 and by 25 turns, 4x4x4 by 40, seeds 0 to 2 | Up to 60 turns per call, up to 6 calls of up to 16,384 tokens |
| Grocery3D | 6 | The 960x540 picture from the shop floor before each move, and what the shopper carries and pays with. Never a wait or a queue list. Seeds 0 to 5 | One move per call (left, right or join), up to 24 moves |
| Store | 6 | The 1024x768 screenshot of the current page before each click, the brief, its own earlier clicks and its own notes. Never the catalogue. Seeds 0 to 5 | One click per call, up to 80 clicks |
| HotelRoom | 6 | The 960x640 picture of the wall it faces and its suitcase before each move, what it brought, and its own earlier moves. Never what is in the room. Seeds 0 to 5 | One move per call (look left, look right, take at x and y, check out), up to 60 moves |
| Labyrinth | 6 | The 960x640 picture of the board before each command, the seconds left, and its own earlier commands. Never the maze, the holes or the marble's position as numbers. Seeds 0 to 5 | One tilt per call (tilt right, tilt toward, seconds), up to 40 commands and 60 seconds of rolling |
| Spacewalk3D | 6 | The 960x640 helmet picture after each batch of moves (with the helmet's oxygen, tether and speed readout), its own earlier moves and its own notes. Never where the failed panel is, or its own position or heading as numbers. Seeds 0 to 5 | 1 to 8 moves per call, up to 40 calls and 200 moves of oxygen |
| Cups | 24 | Every 480x300 frame as its own picture: 3 cups and 6 swaps (34 frames), 5 cups and 12 swaps (51), 5 cups and 30 swaps at two frames a slide (80), 5 cups and 60 swaps at one frame a slide (81), seeds 0 to 5 | One place number |
| EyeRead | 18 | The candidate pages as pictures, then every 640x360 webcam frame as its own picture, three per second: 4 pages of 14 lines with a close camera (73 to 86 pictures), 6 pages of 14 lines (71 to 84), and 10 pages of 16 lines with a faster reader (76 to 89), seeds 0 to 5. Never the page being read | One page number |
| Poker Showdown | 4 | One call per hand with that hand's masked storyboard and every earlier hand and reveal | 0 or 1 |

Every other call gets one reply of up to 16,384 tokens and no retries.

## Limits

- **Maze replies were cut off.** 27 of the 72 maze attempts used the whole 16,384-token reply without submitting a walk and count as losses, including every Claude attempt at 25x40 and 60x100. Those sizes are untested at a larger limit.
- **Keysound is a picture of the sound.** None of these models was sent audio. Chance is about 4% per key.
- **Poker is four hands of a televised match** that is split two hands each, so chance is 50% and a model may know the match.
- **Shuffle** chance is 33% with 3 cards and 20% with 5.
- **Dockyard3D is not the top-down Dockyard test.** There the model got measured positions and sent a whole plan; here it steers from pictures alone. Only GPT-6.3 Astra parked (2 of 9, both from the straight start); every angled or pull-up drive jackknifed or hit the dock. [Its parked drive](dockyard3d/gpt-6.3-astra-straight-0.mp4), rebuilt with `python -m worlds.dockyard3d.film`.
- **Concert3D is not the grid Concert test.** There the friend was circled on a map; here the model has to spot a beanie and jacket among 330 people and walk there. Best is 2 of 6 (GPT-6 Astra, Sonnet 5.5, Haiku 5.5); Opus 5.5 found nobody. Losses ran out of time or commands, mostly walking toward the stage or into the same people. The prompt gives the turning and walking rates but not that every command costs at least half a second, so many small commands cost more than a model would expect. Six seeds is few: a first run under a 4,096-token reply limit, which cut off Fable 5.2 mid-thought, gave GPT-6 Astra 3 of 6 and Sonnet 0 of 6. [A walk that found the friend](concert3d/gpt-6-astra-5.mp4), rebuilt with `python -m worlds.concert3d.film`.
- **Store is not the two-card Shop test.** There the model compared two kettles; here it pages through 24 listings, opens product pages, picks a size, checks ratings, stock and delivery, and places an order. Fable 5.2, Opus 5.5 and both Astras placed the best order 6 of 6; Sonnet 5.5 and Haiku 5.5 got 4 of 6, and every loss was a valid order that cost more than the best one. Winning visits took 24 to 48 clicks. [GPT-6.3 Astra's six visits](store/) and [a Sonnet 5.5 visit that overpaid](store/sonnet-5.5-4.mp4), rebuilt with `python -m worlds.store.film`.
- **HotelRoom is not the six-item Hotel checkout test.** There each item came one at a time with a label; here about 33 unlabelled things lie around four walls and the model has to point at its own. GPT-6.3 Astra packed everything 6 of 6; Fable 5.2, Opus 5.5 and Sonnet 5.5 got 5 of 6, GPT-6 Astra 3 of 6 and Haiku 5.5 0 of 6. Ten of the twelve losses took something that was not the guest's, usually a look-alike; the rest left something behind. [GPT-6.3 Astra's six stays](hotelroom/) and [a GPT-6 Astra stay that took a look-alike](hotelroom/gpt-6-astra-2.mp4), rebuilt with `python -m worlds.hotelroom.film`.
- **Labyrinth is not the Marble test.** Marble rolled along one line; here the marble has speed, walls and nine holes, and the model steers from the picture alone. Fable 5.2 and GPT-6.3 Astra reached the goal 6 of 6, GPT-6 Astra 5 of 6, Opus 5.5 and Sonnet 5.5 2 of 6 and Haiku 5.5 0 of 6. Of the fifteen losses, eight used all 40 commands, six fell in a hole and one ran out the 60-second clock. [GPT-6.3 Astra's six runs](labyrinth/) and [an Opus 5.5 run that fell in a hole](labyrinth/claude-opus-5-5-2.mp4), rebuilt with `python -m worlds.labyrinth.film`.
- **Spacewalk3D is not the grid Spacewalk test.** There the panel and airlock were labelled on a flat map; here the model has to find the amber panel from the helmet, fly to it with thrust that is never damped, and find its way back. GPT-6.3 Astra got back inside 4 of 6 and Fable 5.2 3 of 6; nobody else did. GPT-6 Astra ran out of oxygen on all six. Opus 5.5 and Sonnet 5.5 sent too few moves per call and used all 40 calls on all six; that cap is this harness's, not the environment's. Fable 5.2's three losses were replies cut off at 16,384 tokens mid-walk, and five of Haiku 5.5's six were a reply with no moves. Fable 5.2 and Opus 5.5 were run before two fixes (no repairing or latching through the hull; a fast glancing touch ends the walk) and the Anthropic key then reached its spending limit, so they were not rerun; their saved walks regrade the same under the fixed rules. [GPT-6.3 Astra's six walks](spacewalk3d/) and [a GPT-6 Astra walk that ran out of oxygen](spacewalk3d/gpt-6-astra-0.mp4), rebuilt with `python -m worlds.spacewalk3d.film`.
- **Cups has only the two GPT models so far.** The Anthropic key reached its spending limit before Cups was built. Both GPT models found the ball in all 24 tricks, so Cups does not separate them. Chance is 33% with 3 cups and 20% with 5. [GPT-6.3 Astra's tricks](cups/) are filmed.
