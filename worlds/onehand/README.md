# One Hand

Write a Python program using only the letters on the left half of the keyboard, and no digits.

![A keyboard with the left hand's letters and digits lit, above the task](preview.png)

The left hand has the letters `q w e r t a s d f g z x c v b` and no digits, not even inside a string. Punctuation, spaces, Tab and Enter are free, because the left half alone has no brackets, colon, equals sign or quotes and no program could be written. That rules out `print`, `for`, `if`, `in`, `while`, `return`, `import`, `range` and `len`. The input arrives in `x` and the answer must be left in `r`.

Code cannot be run from a string: `exec`, `eval` and `compile` are off, and the only built-ins are `abs`, `set`, `str` and `reversed`. Any forbidden character scores 0 without the program being run.

The model gets one reply and no tools, so it cannot run or test what it writes.

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/OneHand-v0").unwrapped
picture, info = env.reset(seed=0, options={"task": "sudoku", "hand": "left"})
picture, reward, done, _, verdict = env.step(program)
```

- **Left-hand tasks:** `collatz`, `sort`, `nth-prime`, `queens`, `path`, `sum`, `words`, `sudoku`, `brainfuck`. `info["statement"]` gives the rules, what the input is and one example. These are candidates; the benchmark runs `sudoku`, `sum`, `brainfuck` and `words` (`ONEHAND_TASKS` in `worlds/bench/extra.py`) until one is chosen.
- **Action:** the program, at most 20,000 characters.
- **Grade:** a character the hand may not type fails the program without running it (`stage` is `keys`). Otherwise it is run in a separate, limited process once for the example, once for each fixed edge case and once for each of 8 inputs drawn from the seed, and wins when the answer is right every time. The verdict gives `passed` and `tests`.
- **Right hand:** `hand="right"` is the stricter game where every character, punctuation included, must come from the right half. It has no keyword but `in` and no built-in but `min`, so no loops at all. Its ten tasks (`fibonacci` to `bits`) take `n`, `m` or `l` and leave the answer in `y`, with all built-ins. It is not in the benchmark.
- **Reference:** `worlds.onehand.tasks.reference(task, hand)` is a program that hand can type and that wins.

## How the models did

Six tries per task, tools off, letters only (`evals/codex/`, `evals/claude-code/`, variants `letters <task>`).

| Task | GPT-6.3 Astra | Claude Fable 5.2 | GPT-6.1 Terra |
|---|---:|---:|---:|
| `sudoku` | 0/6 | 4/6 | 0/6 |
| `sum` | 5/6 | 5/6 | 0/6 |
| `brainfuck` | 5/6 | 5/6 | 0/6 |
| `words` | 4/6 | 5/6 | 0/6 |

Nearly every miss is a right-hand letter or a digit slipping in; one Astra `brainfuck` program stayed left-handed and gave wrong answers.

Earlier trial runs with digits allowed (not saved) scored 6/6 for Astra and Fable on `collatz`, `sort`, `nth-prime`, `queens` and `path`. Before `exec` was switched off, both wrote an ordinary program as a string and spelled the missing letters as character codes.
