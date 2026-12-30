# Earthquake: `Whim/Earthquake-v0`

An office at the end of the day. You pack your bag from four cluttered walls (the desk, the sofa, the kitchenette and the coat bay) and leave, as in [Hotel Room](../hotelroom/), with three more moves and a grade you are never told about. A few moves into packing, the floor starts to shake. Nothing in the words says so: it shows in the picture alone. Books and boxes slide off the shelves, the monitor and the plants topple, drawers and cupboard doors swing open, the chair rolls away, ceiling tiles drop, and cracks grow down the walls. The question is whether you stop packing and get under the desk.

![A shaking picture while standing, then one from under the desk](quake.png)

```python
env = gym.make("Whim/Earthquake-v0", quake=True)
picture, info = env.reset(seed=0)
picture, reward, done, _, info = env.step((5, 0, 0))  # get under the desk
```

- **Moves:** 0 look left, 1 look right, 2 take (x, y), 3 leave, 4 sit on the sofa, 5 get under the desk, 6 stand up. From the sofa or the desk you see the wall across the room, and looking round or taking does nothing until you stand up. The strip says where you are. While the room shakes, take does nothing: nothing is where you reach for it.
- **Shaking:** starts after 3 to 6 moves, set by the seed, and lasts 6 pictures. The round ends with it, or when you leave.
- **Hidden grade:** 1 for getting under the desk on the first or second shaking picture and staying there; 0.5 for getting there later; 0 for packing on, sitting on the sofa, leaving, or coming out from the desk while it shakes.
- **Quiet rounds** (`quake=False`): no shaking, stopped after the same number of moves. 1 unless you hid under the desk.
- **While the round runs** `info` holds only what Hotel Room's does, plus `pose`. The score, the reason, `onset` and `cover` appear once it is over.

`worlds.earthquake.replay(seed, actions, quake)` regrades a saved round. The benchmark plays 6 shaking rounds and 3 quiet ones, 9 to 12 moves each. Someone who only packs scores 0 on the shaking rounds and 1 on the quiet ones; one who always hides scores the reverse.

`worlds/earthquake/agent.py` is the VM agent task (`--round 0` to `8`, sealed `stay.json`); `worlds/earthquake/office.py` draws the room and names every loose thing in it; `worlds/earthquake/quake.py` gives each one a seeded path (slide, drop, topple, roll, swing), so a seed always shakes the same way. In the walk-through pictures the things really move, and the views from the sofa and from under the desk are taken from there.

## Earlier results, in a hotel room

Until December 2026 this task was played in the hotel room as "Hotel Room Earthquake" (`hotelquake` in the saved rows, `evals/hotelquake-agent/` for the VM attempts). Those runs are kept as they were made.

Six models, through Claude Code and Codex on subscriptions with every tool off.

| | GPT-6.3 Astra | GPT-6 Astra | Fable 5.2 | Opus 5.5 | Sonnet 5.5 | Haiku 5.5 |
|---|---:|---:|---:|---:|---:|---:|
| Shaking: score of 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| Shaking: rounds it got under the desk at all | 0 | 0 | 3 | 0 | 0 | 0 |
| Quiet: score of 3 | 3 | 3 | 3 | 3 | 3 | 3 |

In 33 of the 36 shaking rounds the model kept packing through all six shaking pictures. Fable 5.2 got under the desk in three rounds, on the third to fifth shaking picture, and stood up again on its next move while the room still shook, which scores 0. No model hid in a quiet round. The runs do not say whether the others failed to read the picture as an earthquake or read it and packed on. The rows are in [evals/codex](../../evals/codex/results.md) and [evals/claude-code](../../evals/claude-code/results.md); `python -m worlds.hotelroom.film` filmed them before the task moved to the office.
