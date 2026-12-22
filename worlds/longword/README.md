# Longword

One keyboard and one rule. Name the longest word the rule lets you type.

![A shuffled keyboard with the left hand's keys shaded, and the rule: alternating hands](preview.png)

On a QWERTY keyboard the left hand alone can type `sweaterdresses`, the right hand alone `hypolimnion`, and the top row `proprietor`. Those answers can be remembered, so only seed 0 is QWERTY. Every other seed shuffles the 26 letters over the same keys, and the word has to be found.

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Longword-v0", rule="left hand").unwrapped
picture, info = env.reset(seed=0)  # 1200x440; info["rows"] is the keys as text
picture, reward, done, _, info = env.step("sweaterdresses")
```

- **Picture:** the three rows of letter keys, with the left hand's keys shaded and the rule written under them. `info["rows"]` gives the same keys as text.
- **Hands:** the left hand types the first five keys of each row and the right hand the rest, as in touch typing.
- **Rule:** `left hand`, `right hand`, `top row`, or `alternating hands` (the word changes hands on every letter).
- **Action:** one word.
- **Words:** the [ENABLE](https://github.com/dolph/dictionary) word list, 172,823 words, public domain, in `words.txt`.
- **Verdict:** `a longest word` only when the word is in the list, obeys the rule and no listed word that obeys the rule is longer. Otherwise `not a word in the list`, `breaks the rule`, or how many letters short it is. `info` then gives every `longest` word. `worlds.longword.replay(seed, rule, word)` regrades a word.

A shuffled keyboard is dealt again until its longest word has at least six letters.
