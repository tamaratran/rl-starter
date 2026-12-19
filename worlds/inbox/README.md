# Time-Travel Inbox

A mail client full of emails sent from different years. Each gets reply A, reply B or nothing, and a reply changes what happens after the year its email was sent. Stop the happening an email was sent because of and that email never existed, so replying to it, or quoting it, is a paradox. One sender is wrong in every claim they make.

![Replies that keep the timeline whole, and the emails they erase](preview.gif)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Inbox-v0", emails=15, happenings=22, wishes=7)
page, info = env.reset(
    seed=0
)  # info["pages"]: every screenshot; info["statement"]: the task
page, reward, done, _, verdict = env.step("AB-A--BBA-A")
```

- **Pictures:** 1180x1000 screenshots, a few emails to a page. Each email shows its sender, year, the happening it was sent because of, the sender's claims about what causes what, and two replies, some of which quote another email. The wanted outcome is in the sidebar.
- **Answer:** one character per email in order: `A`, `B` or `-`.
- **To win:** no reply goes to, or quotes, an email that is never sent; every email that is still sent gets a reply; and every wanted outcome holds (the umbrella is returned, the bakery does not burn down, and several more).
- **The liar:** exactly one sender states only false rules. Each of their rules is also stated truly by someone else, and they contradict at least two different people, so they can be told apart from the emails alone.
- **Sizes:** 10 emails and 15 happenings with up to 5 wanted outcomes, 15 and 22 with up to 7, 18 and 27 with up to 8.
- **Verdict:** `timeline holds`, `paradox`, `left an email unanswered`, or the outcome that failed.
- **Every inbox** is kept only if exactly one of all 3^n ways to answer it wins, between a quarter and half of the emails must be erased, some answers reach the goal only through a paradox, and nothing that wins under the liar's rules really wins. Wanted outcomes are added, up to `wishes`, until one answer is left.

The simulator replays the answer in date order, so grading is exact. `worlds.inbox.replay(seed, text, **VARIANTS[name])` regrades a saved answer; `puzzle["answer"]` is one winning answer found by trying them all.

## Film a model's attempt

```sh
uv run --frozen --all-extras python -m worlds.inbox.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
```
