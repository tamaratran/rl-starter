# Timed Reply

Reply so that the whole request takes exactly 25 seconds. The reply is what gets timed.

![A card reading: your reply must take 25.00 s](preview.png)

The model has no clock and no tools. All it controls is how long it thinks and how much it writes, so it has to know its own speed. What the reply says does not matter.

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/TimedReply-v0", target=25.0, tolerance=1.0).unwrapped
picture, info = env.reset(seed=0)  # the clock starts here
picture, reward, done, _, info = env.step("any text")  # and stops here
```

- **Clock:** starts when `reset` returns and stops when `step` is called, so it times the agent's whole turn. `clock=` swaps in another clock for tests.
- **Action:** the reply, any text.
- **Verdict:** `on time` when the time is within `tolerance` seconds of `target`, otherwise `too fast` or `too slow`. `info` gives `seconds` and how far `off` it was. `worlds.timedreply.grade(seconds)` judges a recorded time.

In the benchmark the time is the one the harness records for the request, from sending it to the whole reply arriving. That includes the network and, for the command line harnesses, the time the program takes to start. Each model gets six attempts, each a new request that is not told how the others went.
