"""The exercises: what is given, what `y` must be, and a program each hand can type that does it."""

import math
import re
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
        "n is a whole number from 1 to 1000. Halve it when it is even and otherwise "
        "replace it by three times itself plus one, until it is 1. Leave in y how "
        "many of those steps that takes.",
        {"n": 6},
        ({"n": 1}, {"n": 2}, {"n": 27}, {"n": 871}),
        number(3, 1000),
        lambda n: collatz(n),
        ONE
        + TWO
        + "k=n\ny=0\n"
        + "y=y+(k>i)\nk=[[k//u,k*(9-6)+i][k-k//u*u],k][k==i]\n" * 178,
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


def queens(x):
    def place(cols):
        if len(cols) == x:
            return 1
        return sum(
            place([*cols, c])
            for c in range(x)
            if all(c != o and abs(c - o) != len(cols) - i for i, o in enumerate(cols))
        )

    return place([])


def nth_prime(x):
    found, k = 0, 1
    while found < x:
        k += 1
        found += prime(k)
    return k


def listed(count, low, high):
    return lambda rng: {"x": [int(v) for v in rng.integers(low, high + 1, count)]}


# The left hand's game: the input is x and the answer r, which it can type, and only the
# built-ins it can type exist. With no loop, branch or return, a loop is a function that
# calls itself, a branch is a choice between two functions, and results come back in lists.
def path(x):
    seen, edge, steps = {(0, 0)}, [(0, 0)], 0
    while edge:
        if (7, 7) in seen:
            return steps
        edge = [
            (a + da, b + db)
            for a, b in edge
            for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if 0 <= a + da < 8 and 0 <= b + db < 8 and x[a + da][b + db] == "."
        ]
        edge = [cell for cell in dict.fromkeys(edge) if cell not in seen]
        seen.update(edge)
        steps += 1
    return -1


def grid(rng):
    rows = [["#" if rng.random() < 0.28 else "." for _ in range(8)] for _ in range(8)]
    rows[0][0] = rows[7][7] = "."
    return {"x": ["".join(row) for row in rows]}


def sum_text(rng, depth=0):
    count = int(rng.integers(2, 4))
    parts = []
    for _ in range(count):
        if depth < 2 and rng.random() < 0.3:
            parts.append("(" + sum_text(rng, depth + 1) + ")")
        else:
            parts.append(str(int(rng.integers(0, 100))))
        parts.append("+-*"[int(rng.integers(0, 3))])
    return "".join(parts[:-1])


def evaluate(x):
    return eval(x, {"__builtins__": {}})  # noqa: S307 -- only ever our own sums


SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
TENS = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()


def words(x):
    def under(a):
        if a < 20:
            return SMALL[a]
        return TENS[a // 10] + ("-" + SMALL[a % 10] if a % 10 else "")

    parts = []
    if x // 1000:
        parts.append(SMALL[x // 1000] + " thousand")
    if x // 100 % 10:
        parts.append(SMALL[x // 100 % 10] + " hundred")
    if x % 100 or not x:
        parts.append(under(x % 100))
    return " ".join(parts)


def typed(number):
    """`number` written with the left hand's digits."""
    clean = lambda n: set(str(n)) <= set("12345")  # noqa: E731
    if clean(number):
        return str(number)
    for a in range(1, number):
        if clean(a) and clean(number - a):
            return f"{a}+{number - a}"
    return "1+" + typed(number - 1)


HARD = {
    c: "q" + "qwertas"[n] for n, c in enumerate("onhiuly")
}  # letters by another name
NAMED = "".join(f"{name}='%c'%({typed(ord(c))})\n" for c, name in HARD.items())


def spelled(text):
    """A left-hand expression for `text`, after `NAMED` has run."""
    return "+".join(HARD.get(c, f"'{c}'") for c in text)


def box(a):
    return a - a % 27 + a % 9 - a % 3


def forced(cells):
    """`cells` (81 characters) with every square filled in that has one possible digit, repeatedly."""
    cells, moved = list(cells), True
    while moved:
        moved = False
        for a in range(81):
            if cells[a] != ".":
                continue
            seen = {
                cells[b]
                for b in range(81)
                if b // 9 == a // 9 or b % 9 == a % 9 or box(b) == box(a)
            }
            free = [d for d in "123456789" if d not in seen]
            if len(free) == 1:
                cells[a], moved = free[0], True
    return "".join(cells)


def rows(cells):
    return [cells[a : a + 9] for a in range(0, 81, 9)]


def sudoku(rng, blanks=40):
    digits = rng.permutation(list("123456789"))
    order = lambda: [
        3 * band + row for band in rng.permutation(3) for row in rng.permutation(3)
    ]  # noqa: E731
    down, across = order(), order()
    full = "".join(
        str(digits[(3 * (r % 3) + r // 3 + c) % 9]) for r in down for c in across
    )
    while True:
        cells = list(full)
        for a in rng.permutation(81)[:blanks]:
            cells[int(a)] = "."
        if forced(cells) == full:
            return {"x": rows("".join(cells))}


HELLO = (
    "++++++++[>++++[>++>+++>+++>+<<<<-]>+>+>->>+[<]<-]>>.>---.+++++++..+++.>>.<-.<.+++.------."
    "--------.>>+.>++."
)


def brain(x, limit=10**6):
    """What the Brainfuck program `x` prints, and how many instructions it runs."""
    tape, at, pc, out, steps, pairs, open_ = {}, 0, 0, "", 0, {}, []
    for place, c in enumerate(x):
        if c == "[":
            open_.append(place)
        elif c == "]":
            pairs[place] = open_.pop()
            pairs[pairs[place]] = place
    while pc < len(x) and steps < limit:
        c, cell = x[pc], tape.get(at, 0)
        if c in "+-":
            tape[at] = (cell + (1 if c == "+" else -1)) % 256
        elif c in "<>":
            at += 1 if c == ">" else -1
        elif c == ".":
            out += chr(cell)
        elif (c == "[" and not cell) or (c == "]" and cell):
            pc = pairs[pc]
        pc, steps = pc + 1, steps + 1
    return out, steps


def printer(rng):
    """A Brainfuck program that prints a few random letters, each built by a loop."""
    code = ""
    for _ in range(int(rng.integers(2, 6))):
        n = int(rng.integers(65, 123))
        a = int(rng.integers(2, 10))
        b, c = divmod(n, a)
        if rng.random() < 0.5:
            code += ">" + "+" * a + "[<" + "+" * b + ">-]<" + "+" * c + ".[-]"
        else:
            code += "-" * (256 - n) + "." + ">+[-<" + "+" * (256 - n) + ">]<"
    return {"x": code}


SKIP = "def z(a,b,c,d):1\n"
LEFT_TASKS = {
    "collatz": Task(
        "x is a whole number from 1 to 1000. Halve it when it is even and otherwise "
        "replace it by three times itself plus one, until it is 1. Leave in r how "
        "many of those steps that takes.",
        {"x": 6},
        ({"x": 1}, {"x": 2}, {"x": 27}, {"x": 871}),
        number(3, 1000, "x"),
        lambda x: collatz(x),
        "r=[1-1]\n"
        "def e(a):1\n"
        "def f(a):\n"
        " r[1-1]+=a>1\n"
        " [f,e][a<3]([a//2,a*3+1][a%2])\n"
        "f(x)\n"
        "r=r[1-1]\n",
    ),
    "sort": Task(
        "x is a list of 12 whole numbers from -1000 to 1000, which may repeat. Leave in "
        "r a list of the same 12 numbers from smallest to largest.",
        {"x": [7, -2, 5, 5, 0, 31, -18, 4, 7, 990, -400, 1]},
        ({"x": [4] * 12}, {"x": list(range(12, 0, -1))}, {"x": list(range(12))}),
        listed(12, -1000, 1000),
        lambda x: sorted(x),
        SKIP + "r=x+[]\n"
        "def c(a,e,t,s):\n"
        " t[1-1]+=[a[1-1]<e,a[1-1]==e][s]\n"
        " [c,z][a[1:]==[]](a[1:],e,t,s)\n"
        "def g(a,b,e,s):\n"
        " t=[1-1]\n"
        " c(x,a[1-1],t,1-1)\n"
        " [c,z][b==[]](b,a[1-1],t,1)\n"
        " r[t[1-1]]=a[1-1]\n"
        " [g,z][a[1:]==[]](a[1:],b+a[:1],1,1)\n"
        "g(x,[],1,1)\n",
    ),
    "nth-prime": Task(
        "x is a whole number from 1 to 100. Leave in r the x-th prime number, counting "
        "2 as the first.",
        {"x": 10},
        ({"x": 1}, {"x": 2}, {"x": 3}, {"x": 100}),
        number(4, 100, "x"),
        lambda x: nth_prime(x),
        SKIP + "def d(a,b,c,e):\n"
        " c[1-1]|=a%b<1\n"
        " [z,d][(b+1)*(b+1)<=a](a,b+1,c,e)\n"
        "def f(a,e,c,b):\n"
        " c[1-1]=1-1\n"
        " [z,d][a>3](a,2,c,e)\n"
        " e-=1-c[1-1]\n"
        " r[1-1]=a\n"
        " [z,f][e>1-1](a+1,e,c,b)\n"
        "r=[1-1]\n"
        "f(2,x,[1-1],1)\n"
        "r=r[1-1]\n",
    ),
    "queens": Task(
        "x is a whole number from 1 to 7. Leave in r the number of ways to place x "
        "chess queens on an x by x board so that no two share a row, a column or a "
        "diagonal.",
        {"x": 4},
        tuple({"x": x} for x in (1, 2, 3, 5, 6, 7)),
        number(1, 7, "x"),
        lambda x: queens(x),
        SKIP + "r=[1-1]\n"
        "def w(a,b,c,d):\n"
        " d[1-1]|=(a[1-1]==b)|(a[1-1]-b==c)|(b-a[1-1]==c)\n"
        " [w,z][a[1:]==[]](a[1:],b,c+1,d)\n"
        "def v(a,b,c,d):\n"
        " r[1-1]+=c==1\n"
        " [s,z][c==1]([b]+a,1-1,c-1,d)\n"
        "def s(a,b,c,d):\n"
        " e=[1-1]\n"
        " [w,z][a==[]](a,b,1,e)\n"
        " [v,z][e[1-1]](a,b,c,d)\n"
        " [s,z][b+1==x](a,b+1,c,d)\n"
        "s([],1-1,x,1)\n"
        "r=r[1-1]\n",
    ),
    "path": Task(
        "x is a list of 8 strings of 8 characters, the rows of a grid from the top, "
        "where '.' is open floor and '#' is a wall. The top-left and bottom-right "
        "squares are open. Leave in r the fewest steps, each to a square above, below, "
        "left or right, that lead from the top-left square to the bottom-right one "
        "over open floor, or -1 if there is no way.",
        {
            "x": [
                "..#.....",
                "#.#.##.#",
                "...#....",
                ".#...#.#",
                ".###.#..",
                "...#.##.",
                "##.#....",
                "...##.#.",
            ]
        },
        (
            {"x": ["........"] * 8},
            {"x": [".#......"] + ["#......."] + ["........"] * 6},
            {
                "x": [
                    ".#.....#",
                    ".#.###.#",
                    ".#.#.#.#",
                    ".#.#.#.#",
                    ".#.#.#.#",
                    ".#.#.#.#",
                    ".#.#.#.#",
                    "...#....",
                ]
            },
            {"x": ["........"] * 6 + ["......##", "......#."]},
        ),
        grid,
        lambda x: path(x),
        "d={}\n"
        "def z(a,b,c):1\n"
        "def g(a,b,c):\n"
        " [z,e][(1-1<=a<4+4)*(1-1<=b<4+4)](a,b,c)\n"
        "def e(a,b,c):\n"
        " [z,f][(x[a][b]=='.')*(d.get((a,b),c+1)>c)](a,b,c)\n"
        "def f(a,b,c):\n"
        " d[a,b]=c\n"
        " g(a+1,b,c+1)\n"
        " g(a-1,b,c+1)\n"
        " g(a,b+1,c+1)\n"
        " g(a,b-1,c+1)\n"
        "g(1-1,1-1,1-1)\n"
        "r=d.get((3+4,3+4),-1)\n",
    ),
    "sum": Task(
        "x is a string holding a sum: whole numbers from 0 to 99 written in digits, "
        "joined by +, - and *, with round brackets around some parts and no spaces. "
        "Leave in r the whole number it comes to, multiplying before adding or "
        "subtracting and working out brackets first.",
        {"x": "12+3*(40-7*2)-9"},
        (
            {"x": "7"},
            {"x": "60-70-80"},
            {"x": "((98))*0+6*7*89"},
            {"x": "2*(3+4*(55-6)*(7+8))-90*10"},
        ),
        lambda rng: {"x": sum_text(rng)},
        lambda x: evaluate(x),
        "s=x+')'\n"
        "q=[1-1]\n"
        "v=[]\n"
        "def z(*a):1\n"
        "def a():\n"
        " [b,c][s[q[1-1]]=='(']()\n"
        "def c():\n"
        " q[1-1]+=1\n"
        " e()\n"
        " q[1-1]+=1\n"
        "def b():\n"
        " v[:]=v+[1-1]\n"
        " w()\n"
        "def w():\n"
        " t=s[q[1-1]]\n"
        " [z,d]['/'<t<':'](t)\n"
        "def d(t):\n"
        " v[-1]=v[-1]*(5+5)+(t>'/')*((t>='1')+(t>='2')+(t>='3')+(t>='4')+(t>='5')"
        "+(t>'5')+(t>str(3+3))+(t>str(3+4))+(t>str(4+4)))\n"
        " q[1-1]+=1\n"
        " w()\n"
        "def f():\n"
        " a()\n"
        " g()\n"
        "def g():\n"
        " [z,ff][s[q[1-1]]=='*']()\n"
        "def ff():\n"
        " q[1-1]+=1\n"
        " a()\n"
        " v[-2:]=[v[-2]*v[-1]]\n"
        " g()\n"
        "def e():\n"
        " f()\n"
        " ee()\n"
        "def ee():\n"
        " t=s[q[1-1]]\n"
        " [z,gg][(t=='+')+(t=='-')](t)\n"
        "def gg(t):\n"
        " q[1-1]+=1\n"
        " f()\n"
        " v[-2:]=[v[-2]+v[-1]*[1,-1][t=='-']]\n"
        " ee()\n"
        "e()\n"
        "r=v[1-1]\n",
    ),
    "words": Task(
        "x is a whole number from 0 to 9999. Leave in r that number in English words, "
        "in lower case with single spaces, a hyphen inside twenty-one to ninety-nine "
        "and no 'and'.",
        {"x": 7342},
        tuple({"x": x} for x in (0, 13, 40, 100, 1000, 9999, 5018, 610)),
        number(0, 9999, "x"),
        lambda x: words(x),
        NAMED + "w=[" + ",".join(spelled(word) for word in SMALL) + "]\n"
        "t=[" + ",".join(spelled(word) for word in TENS) + "]\n"
        "q=x//(25*4*(5+5))\n"
        "d=x//(25*4)%(5+5)\n"
        "a=x%(25*4)\n"
        "b=[w[a%(4*5)],t[a//(5+5)]+('-'+w[a%(5+5)])*(a%(5+5)>1-1)][a>15+4]\n"
        "s=(w[q]+" + spelled(" thousand") + ")*(q>1-1)\n"
        "s+=(' '*(s>'')+w[d]+" + spelled(" hundred") + ")*(d>1-1)\n"
        "s+=(' '*(s>'')+b)*(a>1-1)\n"
        "r=[s,w[1-1]][x<1]\n",
    ),
    "sudoku": Task(
        "x is a Sudoku puzzle with one solution: a list of 9 strings of 9 characters, "
        "the rows from the top, where '.' is an empty square and the rest are the "
        "digits 1 to 9. Leave in r the solved grid in the same form, each row, column "
        "and 3 by 3 box holding every digit once.",
        {
            "x": rows(
                "53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79"
            )
        },
        (),
        sudoku,
        lambda x: rows(forced("".join(x))),
        "def z(*a):1\n"
        "r=[]\n"
        "def s(g,a):\n"
        " [s,t,w,w][(a>35+45)*2+(g[a:a+1]=='.')](g,a+1)\n"
        "def w(g,a):\n"
        " r[:]=r+[g[:4+5]]\n"
        " [w,z][g[4+5:]==''](g[4+5:],a)\n"
        "def t(g,a):\n"
        " a-=1\n"
        " b=a-a%(25+2)+a%(4+5)-a%3\n"
        " f=a-a%(4+5)\n"
        " c=set(g[f:f+4+5]+g[a%(4+5)::4+5]+g[b:b+3]+g[b+4+5:b+12]+g[b+15+3:b+21])\n"
        " v(g,a,c,'1')\n"
        " v(g,a,c,'2')\n"
        " v(g,a,c,'3')\n"
        " v(g,a,c,'4')\n"
        " v(g,a,c,'5')\n"
        " v(g,a,c,str(5+1))\n"
        " v(g,a,c,str(5+2))\n"
        " v(g,a,c,str(5+3))\n"
        " v(g,a,c,str(5+4))\n"
        "def v(g,a,c,e):\n"
        " [s,z][({e}<=c)|(r!=[])](g[:a]+e+g[a+1:],a+1)\n"
        "s(x[1-1]+x[1]+x[2]+x[3]+x[4]+x[5]+x[5+1]+x[5+2]+x[5+3],1-1)\n",
    ),
    "brainfuck": Task(
        "x is a Brainfuck program. The tape is cells of 0 to 255 that all start at 0 "
        "and wrap around (255 + 1 is 0 and 0 - 1 is 255), with the pointer on the "
        "first: + and - change the cell, > and < move the pointer, . prints the cell "
        "as the character with that code, [ jumps past its matching ] when the cell "
        "is 0 and ] jumps back to its matching [ when it is not. There is no input and "
        "the pointer never goes left of the first cell. The program is at most 2000 "
        "characters and stops within 5000 instructions. Leave in r the text it prints.",
        {"x": "++++++++[>+++++++++<-]>.+++."},
        (
            {"x": HELLO},
            {"x": ""},
            {"x": "[.+]-[-]+++++[>++++++++++[>+<-]<-]>>+++.<<+++++++[>>+<<-]>>."},
            {
                "x": "--[>--<+++]>-->+[-<.>]<.[[-]]+++++[>+[>+++<-]<-]>>[<<+>>-]<<[->+++<]>+++."
            },
        ),
        printer,
        lambda x: brain(x)[0],
        "def z(*a):1\n"
        "t={}\n"
        "s=[1-1,1-1,1-1,1]\n"
        "r=['']\n"
        "def da():\n"
        " t[s[1]]=(t.get(s[1],1-1)+1)%(4**4)\n"
        "def db():\n"
        " t[s[1]]=(t.get(s[1],1-1)-1)%(4**4)\n"
        "def dc():\n"
        " s[1]+=1\n"
        "def dd():\n"
        " s[1]-=1\n"
        "def de():\n"
        " r[1-1]+='%c'%t.get(s[1],1-1)\n"
        "def df():\n"
        " s[2:]=[t.get(s[1],1-1)==1-1,1]\n"
        "def dg():\n"
        " b=t.get(s[1],1-1)!=1-1\n"
        " s[2:]=[b,-1]\n"
        " s[1-1]-=2*b\n"
        "def d(c):\n"
        " {'+':da,'-':db,'>':dc,'<':dd,'.':de,'[':df,']':dg}.get(c,z)()\n"
        " s[1-1]+=1\n"
        "def g(c):\n"
        " s[2]+=s[3]*((c=='[')-(c==']'))\n"
        " s[1-1]+=[s[3],1][s[2]==1-1]\n"
        "def e():\n"
        " [d,g][s[2]>1-1](x[s[1-1]:s[1-1]+1])\n"
        "def aa():\n e()\n e()\ndef ab():\n aa()\n aa()\ndef ac():\n ab()\n ab()\ndef ad():\n ac()\n ac()\ndef ae():\n ad()\n ad()\ndef af():\n ae()\n ae()\ndef ag():\n af()\n af()\ndef ba():\n ag()\n ag()\ndef bb():\n ba()\n ba()\ndef bc():\n bb()\n bb()\ndef bd():\n bc()\n bc()\ndef be():\n bd()\n bd()\ndef bf():\n be()\n be()\ndef bg():\n bf()\n bf()\ndef ca():\n bg()\n bg()\nca()\n"
        "r=r[1-1]\n",
    ),
}


def digitless(number):
    """`number` written without digits: `()==()` is one and `-~` adds one."""
    if number < 2:
        return ("-(()<())", "-~(()<())")[number]
    half = f"({digitless(number // 2)}*-~(()==()))"
    return f"-~{half}" if number % 2 else half


def reference(name, hand):
    """A program that hand can type and that wins the task."""
    if hand == "right":
        return TASKS[name].reference
    quoted = re.sub(r"'(\d)'", r"str(\1)", LEFT_TASKS[name].reference)
    return re.sub(r"\d+", lambda found: digitless(int(found[0])), quoted)
