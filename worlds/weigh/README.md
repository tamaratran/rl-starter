# Weigh

One photo of a real plate of food, taken from above. Guess how many grams the food weighs.

![One of the 36 plates](preview.jpg)

Nothing in the picture gives the answer: no scale readout, no label, no name for the food. The clues are what the food is, how much of the plate it covers and how high it is piled.

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Weigh-v0").unwrapped
picture, info = env.reset(seed=0)  # 640x480
picture, reward, done, _, info = env.step(250.0)
```

- **Photo:** one plate or bowl, 640x480. Seeds 0 to 35 show each of the 36 plates once. The plates run from 35 g to 685 g, spaced evenly by ratio, and seeds 0 to 17 already span that range.
- **Action:** the weight of the food alone in grams, from 1 to 5000, without the plate.
- **Verdict:** `right weight` when the guess is within 20% of the scale, else `too light` or `too heavy`. `info` then gives the `guess`, the `grams`, the miss in percent as `off`, the `photo` and the `food` with the grams of each part. `worlds.weigh.replay(seed, guess)` judges a saved guess again.

The same guess for every plate wins at most 3 of the 18 benchmark rounds, and at most 6 of all 36.

## Benchmark

`python -m worlds.bench.extra <model> --env weigh` plays seeds 0 to 17, tools off: one photo, one number. The prompt never names the food. 

| Model | With the photo | Without the photo |
|---|---:|---:|
| GPT-6.3 Astra | 9 of 18 | 2 of 18 |
| Claude Fable 5.2 | 8 of 18 | 2 of 18 |
| GPT-6.1 Terra | 8 of 18 | 2 of 18 |

Eighteen plates cannot rank the three. The runs without the photo (`worlds/bench/blind.py`) are in `evals/blind/weigh/`. `site/scripts/weigh.py` exports the photos, guesses and scores to the site.

## The photos

The plates are from [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) by Google Research (Thames et al., CVPR 2021), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each plate was photographed and weighed in a Google cafeteria; `book.json` keeps the dish id, the total grams and the grams of each ingredient. The 36 plates are from the official test split, chosen by weight only, with no two from the same incremental scan.
