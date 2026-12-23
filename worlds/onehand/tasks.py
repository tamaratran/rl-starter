"""The exercises: what is given, what `y` must be, and a right-hand program that does it."""

import math
from collections.abc import Callable
from dataclasses import dataclass

ONE, TWO, TEN = "i=7-6\n", "u=8-6\n", "o=60//6\n"


@dataclass(frozen=True)
class Task:
    statement: str
    example: dict
    edges: tuple  # inputs every round checks, besides the example
    inputs: Callable  # rng -> one more input
    answer: Callable  # the inputs, by name -> y
    reference: str  # a program the right hand can type
    plain: str = (
        ""  # a shorter ordinary program, where spelling `reference` out is too long
    )


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def collatz(n):
    steps = 0
    while n > 1:
        n, steps = (n // 2 if n % 2 == 0 else 3 * n + 1), steps + 1
    return steps


def prime(n):
    return n > 1 and all(n % d for d in range(2, n))


def number(low, high, name="n"):
    return lambda rng: {name: int(rng.integers(low, high + 1))}


def several(count, low, high):
    return lambda rng: {"l": [int(v) for v in rng.integers(low, high + 1, count)]}


TASKS = {
    "fibonacci": Task(
        "n is a whole number from 0 to 40. Leave in y the n-th Fibonacci number, "
        "counting 0, 1, 1, 2, 3, 5 from n = 0.",
        {"n": 10},
        ({"n": 0}, {"n": 1}, {"n": 40}),
        number(2, 40),
        lambda n: fib(n),
        ONE + "h=0\nj=i\nk=n\n" + "h,j,k=[[h,j,k],[j,h+j,k-i]][k>0]\n" * 40 + "y=h\n",
        "y,b=0,1\nfor _ in range(n):y,b=b,y+b",
    ),
    "factorial": Task(
        "n is a whole number from 0 to 20. Leave in y the factorial of n.",
        {"n": 5},
        ({"n": 0}, {"n": 1}, {"n": 20}),
        number(2, 20),
        lambda n: math.factorial(n),
        "y=7-6\nk=n\n" + "y=y*(k+(k==0))\nk=k-(k>0)\n" * 20,
        "y=1\nfor k in range(n):y*=k+1",
    ),
    "largest": Task(
        "l is a list of five whole numbers from -1000 to 1000. Leave in y the largest.",
        {"l": [3, -8, 41, 0, 17]},
        ({"l": [-5, -5, -5, -5, -5]}, {"l": [-9, -700, -3, -44, -120]}),
        several(5, -1000, 1000),
        lambda l: max(l),
        "y=-min(-l.pop(),-l.pop(),-l.pop(),-l.pop(),-l.pop())\n",
    ),
    "sort": Task(
        "l is a list of three whole numbers from -1000 to 1000. Leave in y a list of "
        "the same three numbers from smallest to largest.",
        {"l": [7, -2, 5]},
        ({"l": [4, 4, 4]}, {"l": [9, 1, 9]}, {"l": [3, 2, 1]}),
        several(3, -1000, 1000),
        lambda l: sorted(l),
        "j=min(l)\nk=-min(-l[0],-l[7-6],-l[8-6])\ny=[j,l[0]+l[7-6]+l[8-6]-j-k,k]\n",
    ),
    "digit-sum": Task(
        "n is a whole number from 0 to 999999999. Leave in y the sum of its decimal digits.",
        {"n": 4096},
        ({"n": 0}, {"n": 999999999}, {"n": 100000000}),
        number(0, 999999999),
        lambda n: sum(map(int, str(n))),
        TEN + "k=n\ny=0\n" + "y=y+k-k//o*o\nk=k//o\n" * 9,
    ),
    "palindrome": Task(
        "n is a whole number from 0 to 999999. Leave in y the number 1 if its decimal "
        "digits read the same backwards, and 0 if they do not.",
        {"n": 12321},
        ({"n": 0}, {"n": 10}, {"n": 999999}, {"n": 123321}, {"n": 7007}),
        lambda rng: (
            {"n": int(str(p) + str(p)[::-1])}
            if rng.integers(2) and (p := int(rng.integers(1, 1000)))
            else {"n": int(rng.integers(0, 1000000))}
        ),
        lambda n: int(str(n) == str(n)[::-1]),
        TEN + "k=n\nj=0\n" + "j=[j,j*o+k-k//o*o][k>0]\nk=k//o\n" * 6 + "y=j==n\n",
    ),
    "gcd": Task(
        "n and m are whole numbers from 1 to 1000. Leave in y their greatest common divisor.",
        {"n": 84, "m": 36},
        ({"n": 1, "m": 1}, {"n": 987, "m": 610}, {"n": 1000, "m": 10}),
        lambda rng: {"n": int(rng.integers(1, 1001)), "m": int(rng.integers(1, 1001))},
        lambda n, m: math.gcd(n, m),
        "n,m=[[n,m],[m,n-n//(m+(m==0))*m]][m>0]\n" * 16 + "y=n\n",
        "while m:n,m=m,n%m\ny=n",
    ),
    "prime": Task(
        "n is a whole number from 0 to 100. Leave in y the number 1 if n is prime, and "
        "0 if it is not.",
        {"n": 97},
        tuple({"n": n} for n in (0, 1, 2, 3, 5, 7, 9, 49, 91, 100)),
        number(0, 100),
        lambda n: int(prime(n)),
        "y=n>7-6\n"
        + "".join(
            f"k={p}\ny=y&((n-n//k*k>0)|(n==k))\n" for p in ("8-6", "9-6", "6-7+6", "7")
        ),
    ),
    "collatz": Task(
        "n is a whole number from 1 to 30. Halve it when it is even and otherwise "
        "replace it by three times itself plus one, until it is 1. Leave in y how "
        "many of those steps that takes.",
        {"n": 6},
        ({"n": 1}, {"n": 2}, {"n": 27}),
        number(3, 30),
        lambda n: collatz(n),
        ONE
        + TWO
        + "k=n\ny=0\n"
        + "y=y+(k>i)\nk=[[k//u,k*(9-6)+i][k-k//u*u],k][k==i]\n" * 111,
        "y=0\nwhile n>1:n,y=(n*3+1 if n%2 else n//2),y+1",
    ),
    "bits": Task(
        "n is a whole number from 0 to 1000000. Leave in y how many 1s its binary "
        "form has.",
        {"n": 13},
        ({"n": 0}, {"n": 1000000}, {"n": 524287}),
        number(0, 1000000),
        lambda n: n.bit_count(),
        ONE + "k=n\ny=0\n" + "y=y+(k&i)\nk=k>>i\n" * 20,
        "y=bin(n).count('1')",
    ),
}


def left(source):
    """Any program, respelled for the left hand: character codes as sums of 55s, 5s and 1s."""

    def code(n):
        parts = ["55"] * (n // 55) + ["5"] * (n % 55 // 5) + ["1"] * (n % 5)
        return "+".join(parts)

    codes = ",".join(code(ord(c)) for c in source)
    return f'exec("%c"*({code(len(source))})%({codes},))\n'


def reference(name, hand):
    """A program that hand can type and that wins the task."""
    task = TASKS[name]
    return task.reference if hand == "right" else left(task.plain or task.reference)
