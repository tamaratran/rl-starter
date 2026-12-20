# Cottage Bowl

Cook, rest, prep and layer a hot-and-cold cottage cheese bowl from an order ticket within 18 steps.

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/CottageBowl-v0")
frame, info = env.reset(seed=0)
```

## Rules

- **Base:** Scoop the requested cottage cheese (`scoop_creamy` or `scoop_lean`). If the tub is watery, drain the whey (`drain_bowl`) before serving.
- **Skillet:** Load the requested skillet item (`pan_item_a` or `pan_item_b`), cook it on `heat_low` / `heat_med` / `heat_high` into the target doneness window without burning it, and let it cool (`rest_pan`, or ambient cooling during other actions) into the target temperature window before calling `plate_pan`. Plating scorching-hot toppings curdles the cold cottage cheese.
- **Layering:** Prep the fresh topping (`prep_fresh`) before `plate_fresh`, add the finisher (`add_finish`) last so it stays crisp, then call `serve`.

Benchmark with:

```sh
uv run --frozen --extra bench python -m worlds.bench anthropic:claude-sonnet-5-5 --env cottagebowl --limit 2
```
