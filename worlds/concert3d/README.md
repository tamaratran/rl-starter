# Concert 3D

Find one friend in a hall of 330 people, from eye level. You are told what they are wearing, for example "yellow beanie and an orange jacket", and that their phone is up. Nothing marks them in the picture, there is no map, and other people wear the same beanie or the same jacket, never both.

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
- **Clock:** turning takes a second per 120 degrees and walking a second per 1.2 m. Walking into someone stops you and costs 1.5 seconds; they step back or aside if they have room. Every command costs at least half a second, so standing still also runs the clock down. The allowance is 25 seconds plus 4 per metre between you and the friend.
- **Verdict:** `met friend` when you stand within a metre of them, `out of time` otherwise. `worlds.concert3d.replay(seed, actions)` regrades any walk.
- **Crowd:** 24 m by 20 m hall, people at least 0.62 m apart and packed tighter toward the stage. The friend stands at least 9 m in. Every seed has a walkable gap all the way to them.
- **Motion:** the crowd bobs, claps, and films, the band plays, and the lights sweep the hall, all as a function of the clock, so a replay draws the same pictures. Nobody's place on the floor changes unless you walk into them.

## Real footage

`Whim/ConcertReal-v0` asks the same question of four real clips: walks through Tomorrowland, a stadium show, and a night lawn concert. You get 40 frames (two a second, 1280x720) and a description such as "the man in a dark cap and glasses standing at the back left of the tent". The person is small, far from the camera, and in view for two or three frames near the end.

```python
env = gym.make("Whim/ConcertReal-v0")
frames, info = env.reset(options={"clip_index": 1})  # info["target"] says who to find
frames, reward, done, _, info = env.step([35, 110, 450])  # frame 35, the point (110, 450)
```

- **Action:** `[frame, x, y]`: a frame the person is in, counting from 1, and a point on them in pixels.
- **Verdict:** `pointed at the person` when the point is within 12 pixels of their box in that frame. The boxes live in each clip's `clip.json` and `key.mp4` and never reach the model.
- **Clips:** `worlds/concert3d/clips/`; `python -m worlds.concert3d.real detach` cuts a new one.

## Film a model's walk

```sh
uv run --frozen --all-extras python -m worlds.concert3d.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
```

The film is rebuilt from the saved commands and refuses to write if the walk regrades differently from the saved score.
