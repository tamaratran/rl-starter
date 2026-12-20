# Time-Travel Inbox

A mail client whose emails were sent from different years and load a few at a time. Each gets reply A, reply B or nothing, final before the next batch loads, and a reply changes what happens after the year its email was sent. Stop the happening an email was sent because of and that email never existed, so replying to it, or quoting it, is a paradox. Two senders are wrong about everything they explain, and the first batch does not show which two.

![Replies that keep the timeline whole, and the emails they erase](preview.gif)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Inbox-v0", emails=16, happenings=24, batches=(7, 3, 3, 3))
page, info = env.reset(seed=0)  # info["pages"]: the first 7 emails; info["statement"]
page, reward, done, _, info = env.step("AB-A--B")  # final; the next 3 emails load
page, reward, done, _, info = env.step("BA-")
```

- **Pictures:** 1180x1000 screenshots, a few emails to a page, of the emails loaded so far with the replies already sent marked. Each email shows its sender, year, the happening it was sent because of, the sender's account, in sentences, of what causes what, and two replies, some of which quote another email. The wanted outcomes are in the sidebar. Emails that have not loaded are not shown.
- **Answer:** for each batch, one character per new email in order: `A`, `B` or `-`. A reply cannot be changed once sent.
- **To win:** when the last batch is answered, no reply goes to, or quotes, an email that is never sent; every email that is still sent gets a reply; and every wanted outcome holds (the umbrella is returned, the bakery does not burn down, and several more).
- **The liars:** exactly two senders give only false accounts. In the first batch each liar disagrees with one honest sender and nobody else has spoken on the matter, so four pairs of senders could be the liars. One liar is shown up by the second batch and the other only by the last.
- **Safe answers:** each batch has exactly one answer that can still end well whichever of the remaining pairs are the liars, going by what has loaded. In the first batch, settling on any one pair leaves more than one answer open, so guessing the liars is not enough.
- **Sizes:** 12 emails in batches of 6, 3, 3; 16 in 7, 3, 3, 3; 20 in 7, 4, 3, 3, 3.
- **Verdict:** `timeline holds`, `paradox`, `left an email unanswered`, `sent N replies to M new emails`, or the outcome that failed.
- **Every inbox** is also kept only if between a fifth and half of the emails must be erased and nothing that wins by believing either liar, or both, really wins. Composing one takes minutes, so `book.txt` lists seeds already found to work for the three sizes; other sizes are searched for at reset.

The simulator replays the answer in date order, so grading is exact. `worlds.inbox.replay(seed, text, **VARIANTS[name])` regrades a saved answer; `puzzle["answer"]` is the safe answer, batch after batch.

## Film a model's attempt

```sh
uv run --frozen --all-extras python -m worlds.inbox.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
```
