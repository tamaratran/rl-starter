# Grocery 3D

Pick a checkout lane from the shop floor. Eight lanes, each with a hanging sign and a real queue: shoppers with baskets, part-filled trolleys and piled-up trolleys. Nothing tells you the wait. [Grocery](../grocery/) printed each lane's wait in a table.

![The reference shopper walking to the fastest lane](preview.gif)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Grocery3D-v0")
picture, info = env.reset(seed=0)  # info["shopper"]: "14 items, paying with a card"
picture, reward, done, _, info = env.step(1)  # 0 left, 1 right, 2 join
```

- **Picture:** 960x540, what you see standing behind the lanes. Queues beside you are easy to count; the one straight ahead hides behind its last shopper, so you sidestep to see it.
- **Signs:** cashier, express (10 items or fewer), card only, cash only, self-checkout (card only) and one closed lane.
- **Wait:** a cashier takes 45 s for a basket, 100 s for a part-filled trolley, 200 s for a piled-up one. Self-checkout has four machines on one queue, so it moves four times as fast.
- **Verdict:** `fastest lane`, `slower lane`, `lane will not serve you` or `lane closed`. After 24 moves you join wherever you stand.
- **Every shop** has one lane at least 20% quicker than the next that serves you, and a quicker lane that will not.

**Longer row:** `gym.make("Whim/Grocery3D-v0", **worlds.grocery3d.LARGE)` has sixteen lanes in one row, two of every kind (so two self-checkouts and two closed lanes), and 48 moves. The row is too long to read from one place: the far signs and queues are small or out of view until you walk along. It is still a single row; there is no second bank of tills. The benchmark runs it as the `16 lanes` variant; saved shops carry `size`, so `replay(seed, actions, **size)` and the film rebuild the same row. [Larger benchmark results](../../evals/larger/README.md)

`worlds.grocery3d.replay(seed, actions)` regrades any saved shop. `solve(env)` is the reference shopper, who knows every wait.

## Film a model's attempt

```sh
uv run --frozen --all-extras python -m worlds.grocery3d.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
```
