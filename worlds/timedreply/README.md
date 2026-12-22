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

## How the models did

Six models, tools off, six replies each, one call at a time. Nobody landed inside 24 to 26 seconds in 36 tries.

| Model | On time | Seconds each reply took |
|---|---:|---|
| GPT-6.3 Astra | 0/6 | 21.6, 44.0, 54.1, 47.6, 54.9, 45.1 |
| GPT-6 Astra | 0/6 | 11.7, 14.4, 16.8, 21.0, 14.9, 34.3 |
| Claude Fable 5.2 | 0/6 | 17.4, 19.9, 17.1, 17.4, 22.6, 21.7 |
| Claude Opus 5.5 | 0/6 | 17.7, 13.9, 16.5, 14.5, 10.8, 15.3 |
| Claude Sonnet 5.5 | 0/6 | 13.5, 12.4, 12.6, 14.7, 11.8, 11.2 |
| Claude Haiku 5.5 | 0/6 | 2.2, 1.3, 1.4, 1.4, 1.3, 1.5 |

The rows are in `evals/codex` and `evals/claude-code`. The times include the Codex or Claude Code program starting up. `python -m worlds.timedreply.film` films a model's six replies as clocks.
