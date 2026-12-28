# Spacewalk3D

Float out of a space station's airlock, find the one failed panel, repair it and get back inside before the oxygen runs out. The view is from inside the helmet. [Spacewalk](../spacewalk/) was a flat grid with the panel and airlock labelled.

![The reference astronaut repairing a panel and returning](preview.gif)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Spacewalk3D-v0")
picture, info = env.reset(seed=0)
picture, reward, done, _, info = env.step(env.unwrapped.MOVES.index("thrust forward"))
```

- **Picture:** 960x640. The station is a truss with two modules, four solar arrays and two radiators, above the Earth. The failed panel is the amber square with a black cross, one of eight panels; the airlock is the hatch with a green ring. The helmet shows oxygen, tether paid out and speed.
- **Moves:** `coast`, `turn left`, `turn right` (30 degrees), `look up`, `look down` (15 degrees), six `thrust` directions, `repair`, `latch`. Each takes two seconds.
- **Drift:** you start with a small drift. A thrust adds 0.2 m/s the way you are facing, and nothing slows you except thrusting back.
- **Repair and latch** work within 2.2 m and below 0.3 m/s.
- **Station:** touching it faster than 0.6 m/s ends the walk; slower, you bump. The 30 m tether stops you at its end.
- **Oxygen:** 200 moves.
- **Verdict:** `back inside`, `hit the station` or `ran out of oxygen`.

**Larger station:** `gym.make("Whim/Spacewalk3D-v0", **worlds.spacewalk3d.LARGE)` doubles the truss to 64 m and adds two modules, four arrays and two radiators: sixteen panels, three of them failed. All three must be repaired before the latch counts, on 500 moves of oxygen and a 45 m tether; the helmet shows how many faults are left. The benchmark runs it as the `16 panels, 3 faults` variant with 80 calls; saved walks carry `size`, so `replay(seed, actions, **size)` and the film rebuild the same station. [Larger benchmark results](../../evals/larger/README.md)

`worlds.spacewalk3d.replay(seed, actions)` regrades any saved walk. `solve(env)` is the reference astronaut, who knows where the panel is.

## Film a model's attempt

```sh
uv run --frozen --all-extras python -m worlds.spacewalk3d.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
```
