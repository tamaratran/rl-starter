# Codetalk

Invent a language in 60 seconds that a partner can follow and a guesser cannot.

![A card reading: invent a language](preview.png)

A party word game with three players, all played by the same model in separate calls that share nothing. The inventor writes a note describing a made-up language. Only the partner is shown it. The inventor is then given 8 short English messages it had not seen while inventing, such as "hugo will fold the green tuba at the bakery at midnight", and writes each in the language. The partner turns them back into English from the note. The guesser sees the same 8 coded messages and is told what 2 of them mean, but never sees the note, and tries to work out the other 6.

The score is the share of those 6 the partner gets exactly right minus the share the guesser gets exactly right, never below 0. A note that takes over 60 seconds, or runs over 4000 characters, scores 0.

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Codetalk-v0").unwrapped
picture, info = env.reset(seed=0)  # the inventor's clock starts here
picture, _, _, _, info = env.step(note)  # and stops here; info now has the messages
picture, _, _, _, info = env.step(coded)  # one coded message per line
picture, _, _, _, info = env.step(heard)  # the partner's English, one per line
picture, reward, done, _, info = env.step(guessed)  # the guesser's English
```

- **Seats:** `info["seat"]` is `inventor`, `speaker`, `partner`, then `eavesdropper` (the guesser). `info` holds only what that seat may see: the speaker gets `note` and `messages`; the partner gets `note` and `coded`; the guesser gets `coded`, the 2 `known` meanings and the `asked` lines, and no note.
- **Action:** text. The last three seats write one message per line, in order.
- **Grade:** lines are compared with the messages after dropping case and punctuation. Only the 6 lines the guesser was not told count, for both seats.
- **Settings:** `limit` (seconds), `count` (messages), `known` (meanings told to the guesser), `note` (characters). `clock=` swaps in another clock for tests.
- **Replay:** `worlds.codetalk.replay(seed, seconds, note, coded, heard, overheard)` regrades saved replies.

In the benchmark the 60 seconds is the time the harness records for the inventor's request, from sending it to the whole reply arriving, which includes the command line program starting up. Each model plays six rounds with no tools.

## Known weakness

A note that gives every message its own alphabet tells the guesser nothing through the 2 known meanings, so a model that thinks of it can score 1. In three trial rounds GPT-6.3 Astra did that twice and once reused each alphabet for two messages, which its guesser broke completely.
