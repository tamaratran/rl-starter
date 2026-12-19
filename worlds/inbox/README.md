# Time-Travel Inbox

A mail client full of emails sent from different years. Each gets reply A, reply B or nothing, and a reply changes what happens after the year its email was sent. Stop the happening an email was sent because of and that email never existed, so replying to it, or quoting it, is a paradox. Two senders are wrong about everything they explain.

![Replies that keep the timeline whole, and the emails they erase](preview.gif)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Inbox-v0", emails=16, happenings=24, wishes=8)
page, info = env.reset(
    seed=0
)  # info["pages"]: every screenshot; info["statement"]: the task
page, reward, done, _, verdict = env.step("AB-A--BBA-AB--A")
```

- **Pictures:** 1180x1000 screenshots, a few emails to a page. Each email shows its sender, year, the happening it was sent because of, the sender's account, in sentences, of what causes what, and two replies, some of which quote another email. The wanted outcome is in the sidebar.
- **Answer:** one character per email in order: `A`, `B` or `-`.
- **To win:** no reply goes to, or quotes, an email that is never sent; every email that is still sent gets a reply; and every wanted outcome holds (the umbrella is returned, the bakery does not burn down, and several more).
- **The liars:** exactly two senders give only false accounts. Each false account is also given truly by someone else, each liar contradicts at least three honest senders, and no other pair of senders could be set aside to leave the rest in agreement, so the two can be told apart from the emails alone.
- **Sizes:** 12 emails and 18 happenings with up to 6 wanted outcomes, 16 and 24 with up to 8, 20 and 30 with up to 9. A 20-email inbox can take a few minutes to compose.
- **Verdict:** `timeline holds`, `paradox`, `left an email unanswered`, or the outcome that failed.
- **Every inbox** is kept only if exactly one of all 3^n ways to answer it wins, between a quarter and half of the emails must be erased, some answers reach the goal only through a paradox, and nothing that wins by believing either liar, or both, really wins. Wanted outcomes are added, up to `wishes`, until one answer is left.

The simulator replays the answer in date order, so grading is exact. `worlds.inbox.replay(seed, text, **VARIANTS[name])` regrades a saved answer; `puzzle["answer"]` is one winning answer found by trying them all.

## Film a model's attempt

```sh
uv run --frozen --all-extras python -m worlds.inbox.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
```
