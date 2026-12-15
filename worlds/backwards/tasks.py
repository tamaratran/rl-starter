"""Small Python exercises with a reference answer and seeded hidden inputs."""

import string
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Exercise:
    statement: str
    example: tuple
    reference: Callable
    inputs: Callable


def words(rng, count, letters="abcde", longest=4):
    return [
        "".join(rng.choice(list(letters), size=rng.integers(1, longest + 1)))
        for _ in range(count)
    ]


def numbers(rng, low=-20, high=20, longest=9):
    return [int(v) for v in rng.integers(low, high, size=rng.integers(0, longest + 1))]


def even_sum(values):
    return sum(v for v in values if v % 2 == 0)


def palindrome(text):
    kept = [c.lower() for c in text if c.isalnum()]
    return kept == kept[::-1]


def run_lengths(text):
    runs = []
    for c in text:
        if runs and runs[-1][0] == c:
            runs[-1][1] += 1
        else:
            runs.append([c, 1])
    return "".join(f"{c}{n}" for c, n in runs)


def fizzbuzz(n):
    return [
        "FizzBuzz"
        if i % 15 == 0
        else "Fizz"
        if i % 3 == 0
        else "Buzz"
        if i % 5 == 0
        else str(i)
        for i in range(1, n + 1)
    ]


def merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def caesar(text, shift):
    lower = string.ascii_lowercase
    return "".join(
        lower[(lower.index(c) + shift) % 26] if c in lower else c for c in text
    )


def top_word(text):
    counts = {}
    for word in text.split():
        counts[word] = counts.get(word, 0) + 1
    return min(counts, key=lambda word: (-counts[word], word)) if counts else ""


def balanced(text):
    pairs, stack = {")": "(", "]": "[", "}": "{"}, []
    for c in text:
        if c in "([{":
            stack.append(c)
        elif c in pairs and (not stack or stack.pop() != pairs[c]):
            return False
    return not stack


def transpose(rows):
    return [list(column) for column in zip(*rows)]


def roman(text):
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    for c, following in zip(text, text[1:] + " "):
        total += -values[c] if values.get(following, 0) > values[c] else values[c]
    return total


def to_roman(n):
    out = ""
    for value, mark in zip(
        (1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1),
        ("M", "CM", "D", "CD", "C", "XC", "L", "XL", "X", "IX", "V", "IV", "I"),
    ):
        out += mark * (n // value)
        n %= value
    return out


def insert_at(values, target):
    return sum(v < target for v in values)


def intervals(rng):
    starts = rng.integers(0, 30, size=rng.integers(0, 7))
    return [[int(s), int(s + rng.integers(0, 8))] for s in starts]


def brackets(rng):
    return "".join(rng.choice(list("()[]{}a"), size=rng.integers(0, 9)))


def mirrored(rng):
    """A palindrome on about half of the draws, otherwise an unrelated second half."""
    half = "".join(words(rng, 1, "abc", 4))
    back = half[::-1] if rng.random() < 0.5 else "".join(words(rng, 1, "abc", 4))
    return half + str(rng.choice([" ", "!", "x"])) + back.upper()


def matrix(rng):
    height, width = int(rng.integers(1, 4)), int(rng.integers(1, 4))
    return [[int(v) for v in rng.integers(0, 10, size=width)] for _ in range(height)]


EXERCISES = {
    "even-sum": Exercise(
        "Return the sum of the even integers in the list `values`.",
        ([3, 4, -6, 7],),
        even_sum,
        lambda rng: (numbers(rng),),
    ),
    "palindrome": Exercise(
        "Return True when `text` reads the same in both directions, ignoring case and every character that is not a letter or digit.",
        ("Never odd, or even",),
        palindrome,
        lambda rng: (mirrored(rng),),
    ),
    "run-lengths": Exercise(
        "Encode `text` as each run of a repeated character followed by the run's length.",
        ("aaabcc",),
        run_lengths,
        lambda rng: ("".join(rng.choice(list("ab"), size=rng.integers(0, 10))),),
    ),
    "fizzbuzz": Exercise(
        'Return a list for 1 through `n`: "Fizz" for multiples of 3, "Buzz" for multiples of 5, "FizzBuzz" for both, otherwise the number as a string.',
        (5,),
        fizzbuzz,
        lambda rng: (int(rng.integers(0, 31)),),
    ),
    "merge-intervals": Exercise(
        "Merge the overlapping or touching `[start, end]` intervals and return them as lists sorted by start.",
        ([[5, 8], [1, 3], [2, 4]],),
        merge,
        lambda rng: (intervals(rng),),
    ),
    "fibonacci": Exercise(
        "Return the `n`th Fibonacci number, where the 0th is 0 and the 1st is 1.",
        (10,),
        fibonacci,
        lambda rng: (int(rng.integers(0, 60)),),
    ),
    "caesar": Exercise(
        "Shift each lowercase letter of `text` forward by `shift` places, wrapping after z. Leave every other character unchanged.",
        ("xyz abc!", 3),
        caesar,
        lambda rng: (" ".join(words(rng, 3, "axyz,")), int(rng.integers(0, 60))),
    ),
    "top-word": Exercise(
        "Return the most frequent whitespace-separated word in `text`. Break ties by choosing the alphabetically first word. Return an empty string when there are no words.",
        ("b a b a c",),
        top_word,
        lambda rng: (" ".join(words(rng, int(rng.integers(0, 9)), "ab", 2)),),
    ),
    "balanced": Exercise(
        "Return True when every bracket in `text` among ( ) [ ] { } is closed by the matching bracket in the correct order. Ignore other characters.",
        ("{[a](b)}",),
        balanced,
        lambda rng: (brackets(rng),),
    ),
    "transpose": Exercise(
        "Return the transpose of the rectangular matrix `rows` as a list of lists.",
        ([[1, 2, 3], [4, 5, 6]],),
        transpose,
        lambda rng: (matrix(rng),),
    ),
    "roman": Exercise(
        "Return the integer value of the Roman numeral `text`.",
        ("MCMXCIV",),
        roman,
        lambda rng: (to_roman(int(rng.integers(1, 4000))),),
    ),
    "insert-position": Exercise(
        "`values` is sorted in ascending order. Return the leftmost index at which `target` can be inserted to keep it sorted.",
        ([1, 3, 3, 7], 3),
        insert_at,
        lambda rng: (sorted(numbers(rng, 0, 12)), int(rng.integers(0, 12))),
    ),
}
