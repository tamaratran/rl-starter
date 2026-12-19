# PixelDiff

Fix planted CSS layout bugs to match a target UI mockup, graded deterministically by pixel diff.

## Observation & Action

- **Observation:** `960x520` RGB image showing the target mockup on the left and the current broken render on the right.
- **`info`:** includes `stylesheet` (current CSS), `html` (DOM structure), `pixel_match` (fraction of matching pixels), `mean_abs_diff`, and `bugs_remaining`.
- **Action:** a CSS patch string (up to 4,000 characters), e.g. `.modal { z-index: 20; } .modal-actions { justify-content: flex-end; }`.
- **Grading:** deterministic Pillow + flexbox/positioning renderer; wins when `pixel_match >= 0.999` within 8 tries.

## Scenes & Planted Bugs

Seeds sample from four realistic UI scenes (`pricing`, `modal`, `dashboard`, `checkout`) with four planted layout bugs each: wrong `z-index`, `flex-direction`, `justify-content`, `align-items`, `overflow: hidden` clipping badges, `order` swaps, `top` offsets, `gap`, `text-align`, and `border-radius`.

```python
import gymnasium as gym
import worlds  # noqa: F401
from worlds.pixeldiff import solve

env = gym.make("Whim/PixelDiff-v0")
obs, info = env.reset(seed=0)
for patch in solve(env.unwrapped):
    obs, reward, terminated, truncated, info = env.step(patch)
```

Render a step-by-step replay video with pixel-diff highlighting:

```sh
uv run --frozen python -m worlds.pixeldiff.film pixeldiff.mp4 --seed 0
```
