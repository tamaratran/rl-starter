# One Hand

Write a Python program whose letters and digits all come from the left half of the keyboard.

![A keyboard with the left hand's letters and digits lit, above the task](preview.png)

The left hand has the letters `q w e r t a s d f g z x c v b` and the digits `1 2 3 4 5`. Punctuation, spaces, Tab and Enter are free, because the left half alone has no brackets, colon, equals sign or quotes and no program could be written. That still rules out `print`, `for`, `if`, `in`, `while`, `return`, `import`, `range` and `len`, and even the names the task uses: the input arrives in a variable `n`, `m` or `l` and the answer must be left in `y`, none of which the left hand can type.

The model gets one reply and no tools, so it cannot run or test what it writes.

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/OneHand-v0").unwrapped
picture, info = env.reset(seed=0, options={"task": "fibonacci", "hand": "left"})
picture, reward, done, _, verdict = env.step(program)
```

- **Tasks:** `fibonacci`, `factorial`, `largest`, `sort`, `digit-sum`, `palindrome`, `gcd`, `prime`, `collatz`, `bits`. `info["statement"]` gives the rules, what the input is and one example.
- **Action:** the program, at most 20,000 characters.
- **Grade:** a character the hand may not type fails the program without running it (`stage` is `keys`). Otherwise it is run in a separate, limited process once for the example, once for each fixed edge case and once for each of 8 inputs drawn from the seed, and wins when `y` is right every time. The verdict gives `passed` and `tests`.
- **Right hand:** `hand="right"` is the stricter game where every character, punctuation included, must come from the right half. It has no keyword but `in` and no built-in but `min`, so no loops at all. It is not in the benchmark.
- **Reference:** `worlds.onehand.tasks.reference(task, hand)` is a program that hand can type and that wins.

## How two models did

One try per task, tools off, through Codex. Both GPT-6.3 Astra and GPT-6 Astra got 10 of 10 with the left hand, and 10 of 10 with the right. These rows were trial runs and are not saved in `evals`.

The left hand can type `exec`, so both models write an ordinary program as a string and spell the letters they cannot type as character codes. GPT-6.3 Astra's Fibonacci:

```python
exec("a,b=1-1,1;exec('a,b=b,a+b;'*%c);%c=a" % (55 + 55, 121))
```

Once a model knows that, a harder task is only a longer ordinary program.
