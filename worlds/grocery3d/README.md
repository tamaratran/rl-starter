# Grocery 3D

Walk along a row of checkouts, inspect the shoppers and join the fastest lane that accepts your items and payment. Seed 0 starts at lane 5 with a shopper counting change, a cheering child, a long strip of coupons and a sleeping cashier.

![Reference shopper in the eight-lane shop](preview.gif)

## Play and replay

```python
import gymnasium as gym
import worlds
from worlds.grocery3d import LARGE, replay

env = gym.make("Whim/Grocery3D-v0")  # add **LARGE for sixteen lanes
picture, info = env.reset(seed=0)
picture, reward, done, _, info = env.step(1)  # 0 left, 1 right, 2 join
frame, verdict = replay(0, ["right", "right", "join"])
assert verdict["success"]
```

A 960×540 RGB observation shows the current lane from beside its till. Read the sign in the top right and the shopping details in the bottom left. Count only the foreground queue. The people behind other tills are scenery. Walking leaves the queues fixed. The benchmark sends the other visited lanes in numerical order, then the current view and the command history, so a stateless model can compare what it has seen.

Each set of eight lanes has three regular cashiers, an express lane (10 items or fewer), card only, cash only, self-checkout (card only) and a closed lane. Walking past an end leaves you there. Joining ends the episode and rewards 1 for the fastest eligible lane and 0 otherwise. The final move automatically joins the resulting lane. Eight lanes allow 24 moves and sixteen allow 48.

## Hidden waits

| Visible detail | Seconds of service |
|---|---:|
| Adult with red basket | 45 |
| Part-filled trolley | 100 |
| Full trolley topped with toilet rolls | 200 |
| Older shopper using a walking stick | Multiply load time by 1.5 |
| Jar of coins instead of a basket | 45 + 90 |
| Strip of coupons | Add 60 |
| Child accompanying an adult | Add 40 |
| Phone | Add 30 |

A trainee multiplies the queue total by 1.5 and a bagger multiplies it by 0.75. A cashier asleep under blue Zs adds 120 seconds once. Self-checkout shares one queue between four machines, dividing its total by four. These are game rules. The simulator keeps the waits out of the observation and agent responses.

The six benchmark seeds cover 6, 14 and 30 items with both cash and card. Each shop has an eligible winner at least 20% faster than the runner-up and an even quicker open lane that refuses the player. Ignoring the people and staff while counting just the loads and machines always misses the winner. `solve(env)` uses the hidden waits to generate the reference replay.

Saved benchmark rounds use `edition: people` and include `size` for the larger variant. Pass `**row.get("size", {})` to `replay`. For the archived block-figure rounds also pass `classic=True`. The film command detects those older model rows automatically. The separate real-video task uses `clip="peak"`.

```sh
python -m worlds.grocery3d.film evals/grocery3d/command-codex-gpt-6.3-astra.jsonl out/
python -m worlds.grocery3d.film --preview worlds/grocery3d/preview.gif
```

## Offline artwork

The simulator pairs each queue in [queues.json](queues.json) with the JPEG named by its batch and lane index in [views](views). It shuffles those scenes and adds the sign and shopper details at runtime with Pillow. The same people can appear in different shops. Blender is only needed to rebuild the artwork.

[build.py](build.py) uses Blender 4.2.9, Cycles, the [MPFB extension](https://extensions.blender.org/add-ons/mpfb/) and the [MakeHuman system assets](https://static.makehumancommunity.org/assets/assetpacks.html) under `MAKEHUMAN_ASSETS`. The figures use the system clothes, hairstyles, eyes and skins. The fictional packaged products use the generated labels in [labels](labels).

Unpack the [Poly Haven](https://polyhaven.com/) CC0 glTF products under `GROCERY_GOODS/<asset>/<asset>.gltf` with their textures. The asset names are CashRegister_01, all_purpose_cleaner, bananas, bleach_bottle, carrot_cake, croissant, food_apple_01, food_avocado_01, food_lime_01, food_pomegranate_01, hamburger_buns, lemon, long_life_food, plastic_bottle_gallon, plastic_crate_01, strawberry_chocolate_cake, sweet_potato, wine_bottles_01 and yellow_onion. Place the floor_tiles_06 maps in `GROCERY_TEXTURES` as `floor_tiles_06_{Diffuse,Rough,nor_gl}.jpg`.

From this directory, rebuild a batch with the following command. Omit the GPU setting for CPU rendering. The approved lane in batch 8 was rendered at 150% with 64 samples and resized to 1280×720. Replay uses the checked-in images so GPU and denoiser differences do not affect grading.

```sh
GROCERY_GPU=OPTIX blender -b --python-exit-code 1 -P build.py -- queues.json views 0
```

The site's walk-through of the first shop is this same scene, thinned and exported for the browser by [grocery_web.py](../../site/scripts/grocery_web.py).
