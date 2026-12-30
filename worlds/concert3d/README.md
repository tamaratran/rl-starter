# Concert 3D

Find one friend in a hall of 600 people, from eye level. You are told what they are wearing, for example "yellow beanie and an orange jacket", and that their phone is up. Nothing marks them in the picture, there is no map, and other people wear the same beanie or the same jacket, never both.

![The reference walk through the crowd](preview.gif)

The preview is a reference walk that knows where everyone stands. Models do not get that.

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Concert3D-v0")
picture, info = env.reset(seed=0)  # 640x360 RGB; info["friend"] says what to look for
picture, reward, done, _, info = env.step([30, 2.5])  # turn 30 degrees left, walk 2.5 m
```

- **Action:** `[turn_deg, walk_m]`, a turn of up to 180 degrees either way (positive is left), then a walk of up to 3 m straight ahead.
- **Clock:** turning takes a second per 120 degrees and walking a second per 1.2 m. Walking into someone stops you and costs 1.5 seconds; they step back or aside if they have room. Walk into five people and you are thrown out. Every command costs at least half a second, so standing still also runs the clock down. The allowance is 25 seconds plus 4 per metre between you and the friend.
- **Verdict:** `met friend` when you stand within a metre of them, `thrown out` on the fifth person you walk into, `out of time` otherwise. `worlds.concert3d.replay(seed, actions)` regrades any walk.
- **Crowd:** 24 m by 20 m hall. People stand in groups, at least 0.5 m apart and packed tighter toward the stage, with winding aisles between the groups. The friend stands at least 9 m in. Every seed has a walkable gap all the way to them.
- **Larger venue:** `gym.make("Whim/Concert3D-v0", **worlds.concert3d.LARGE)` is a 48 m by 40 m hall of 2,400 people at the same crowding, with the stage set centred. The friend can be 40 m away and a few pixels tall from the door. The benchmark runs it as the `2,400 people` variant with 80 commands; saved walks carry `size`, so `replay(seed, actions, **size)` and the film rebuild the same hall. [Larger benchmark results](../../evals/larger/README.md)
- **Motion:** the crowd bobs, claps, and films, the band plays, and the lights sweep the hall, all as a function of the clock, so a replay draws the same pictures. Nobody's place on the floor changes unless you walk into them.

## Film a model's walk

```sh
uv run --frozen --all-extras python -m worlds.concert3d.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
```

The film shows each picture and message the model was given, its reply, and the walk that followed, beside a view of the hall from above that the model never sees. It is rebuilt from the saved commands and refuses to write if the walk regrades differently from the saved score.
