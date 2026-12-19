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

No model has been run on it yet.
