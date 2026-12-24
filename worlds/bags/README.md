# Bags

A row of designer handbags for resale. Say which are fake.

![The catalogue photo and three bags for sale](preview.jpg)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Bags-v0", count=8, tells=1, quiet=False).unwrapped
photos, info = env.reset(seed=0)
photos, reward, done, _, info = env.step([0, 1, 0, 0, 1, 1, 0, 1])
```

- **Photos:** `count + 1` pictures, each 720x720. The first is the catalogue photo of the genuine bag. The rest are the bags for sale, captioned Bag 1 upward.
- **The house:** Verelle is invented, so nothing about it can be known in advance; the catalogue photo is the only reference. Each episode picks one of four colourways for every bag in it.
- **Fakes:** each bag is fake or genuine with equal chance, with at least one of each. A fake has `tells` things wrong with it (1 to 3), out of the stamp's spelling, spacing, typeface and city line, the stitch count on the front strap, the handle tabs' shape and rivets, the metal's colour, the lock's shape, and the print's direction, flowers and alignment.
- **`quiet`:** when true the tells are the subtle kind: one letter of the stamp wrong, one stitch more or fewer, five petals where there should be four, a paler gold.
- **Not a tell:** sellers photograph on different surfaces, in different light, tilted up to five degrees, nearer or further, with the handle lying differently.
- **Action:** fake (1) or genuine (0) for every bag.
- **Verdict:** `every bag right` only when all are called correctly. `info` gives `wrong`, `fakes` and each fake's `tells`. `worlds.bags.replay(seed, count, tells, quiet, fakes)` regrades a list of bag numbers.

The bags are drawn by code and look like a clean illustration, not a photograph.

## Results

Wins of six seeds a tier. The Claude models ran through Claude Code on a Max plan and the Astra models through Codex on a ChatGPT plan, with every tool off, so compare across the two with care. The saved attempts are in [evals/claude-code](../../evals/claude-code/) and [evals/codex](../../evals/codex/); all 216 regrade to the same score with `replay`.

| Tier | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 | GPT-6 Astra | GPT-6.3 Astra |
|---|---:|---:|---:|---:|---:|---:|
| 4 bags, obvious tells | 4 | 5 | 5 | 6 | 3 | 6 |
| 8 bags, obvious tells | 0 | 2 | 2 | 3 | 1 | 6 |
| 12 bags, subtle tells | 0 | 0 | 1 | 1 | 1 | 2 |

## Real pairs

The site's Bags page uses real handbags instead: six pairs cut from @foreignobjects' "can you spot the fake" TikTok clips, the two bags side by side in matching close-ups, with captions, labels and the presenter cropped away. The model gets 2 frames per second and says which side the counterfeit is on. Each pair is asked twice, as filmed and with the two bags swapped, so always naming one side gets half. The answers are the seller's own follow-up videos. The footage is not in this repository and is not licensed for reuse.

`python -m worlds.bench.bagsreal FRAMES MODEL` runs it; the attempts and what each request sent are in [evals/bagsreal](../../evals/bagsreal/).

| | GPT-6.3 Astra | Fable 5.2 |
|---|---:|---:|
| Right, of 12 | 11 | 12 |

Both ran on subscriptions with every tool off. GPT-6.3's miss was the first Speedy pair as filmed.
