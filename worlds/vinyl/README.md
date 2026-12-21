# Vinyl

One close-up photograph of a record's groove. Name the notes of the tune cut into it.

![Twelve grooves of a 45 rpm record, each a different note, over a millimetre rule](preview.jpg)

A record's groove swings from side to side in the shape of the sound. A steady note makes even waves, and the length of one wave is the speed of the groove past the needle divided by the note's pitch. This record holds a slow tune, one steady note for each turn, so the grooves lying side by side in the picture are the notes in order.

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Vinyl-v0", count=8, sharps=False).unwrapped
picture, info = env.reset(seed=0)  # 1800x580: 12 mm of record over a rule
names = ["E4", "B4", "C4", "E4", "C5", "F4", "E4", "D4"]
picture, reward, done, _, info = env.step([info["notes"].index(n) for n in names])
```

- **Picture:** 12 mm by 3.4 mm of the record at 150 pixels a millimetre, with a millimetre rule under it. The needle plays the top groove first. The top and bottom grooves are silent turns before and after the tune.
- **Given:** `info` has the speed (45 rpm), how far the first note's groove is from the spindle (`radius_mm`, 55 to 84 mm, new each episode), the distance between grooves (0.2 mm) and the note names to choose from.
- **Notes:** `count` of them, 1 to 12, no note twice in a row. White keys from C3 to C5 (15 choices), or with `sharps=True` every key (25 choices, neighbours 6% apart in wave length).
- **Action:** one index into `info["notes"]` for every note, in the order they play.
- **Verdict:** `every note right` only when all are. `info` then gives `wrong` and the `tune`. `worlds.vinyl.replay(seed, count, sharps, names)` regrades a list of names.

`worlds.vinyl.reader.read(picture, radius, notes, count)` reads the tune back from the picture alone by tracing each groove and fitting its waves. It gets all 60 of the first 20 seeds at each benchmark size, so the picture holds the answer.

## How real it is

The sizes are a 7 inch single's: grooves 0.2 mm apart and 0.065 mm wide, swinging up to 0.045 mm, with higher notes cut smaller, and each note has two overtones. The picture has dust, fibres, scratches, lens blur, sensor noise, uneven lamp light, a little tilt and the curve of the record.

Two things are not real. The picture is drawn by code, not photographed. And real music changes many times in one turn; a tune of one note a turn was chosen so that one still picture can hold it.

## Results

Wins of six seeds a size. The Claude models ran through Claude Code on a Max plan and the Astra models through Codex on a ChatGPT plan, with every tool off, so compare across the two with care. The saved attempts are in [evals/claude-code](../../evals/claude-code/) and [evals/codex](../../evals/codex/); all 108 regrade to the same score.

| Size | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 | GPT-6 Astra | GPT-6.3 Astra |
|---|---:|---:|---:|---:|---:|---:|
| 4 notes, white keys | 0 | 2 | 3 | 5 | 5 | 6 |
| 8 notes, white keys | 0 | 0 | 0 | 1 | 6 | 6 |
| 12 notes, all keys | 0 | 0 | 0 | 0 | 0 | 5 |

GPT-6.3 Astra missed one note in 216. The Claude models read the rough pitch but are usually a note or two out. `python -m worlds.vinyl.film` films a saved round: it flies down to the turning record, takes the photograph, and names each groove.
