"""Programming exercises that take a long function, each with a reference answer and seeded hidden inputs."""

from collections.abc import Callable
from dataclasses import dataclass

from . import references


@dataclass(frozen=True)
class Exercise:
    statement: str
    example: tuple
    reference: Callable
    inputs: Callable


def pick(rng, choices):
    return choices[int(rng.integers(len(choices)))]


def some(rng, low, high):
    return int(rng.integers(low, high + 1))


def machine(rng):
    n, m = some(rng, 2, 8), some(rng, 2, 29)
    count = [f"PUSH {n}", "loop:", "DUP", "PRINT", "PUSH 1", "SUB", "DUP", "JNZ loop"]
    total = ["PUSH 0", "STORE s", f"PUSH {n}", "STORE i", "top:", "LOAD i", "JZ end"]
    total += ["LOAD s", "LOAD i", "ADD", "STORE s", "LOAD i", "PUSH 1", "SUB"]
    total += ["STORE i", "JMP top", "end:", "LOAD s", "PRINT"]
    square = [f"PUSH {n}", "CALL square", "PRINT", f"PUSH {m}", "CALL square"]
    square += ["PRINT", "HALT", "square:", "DUP", "MUL", "RET"]
    gcd = [f"PUSH {m * n}", f"PUSH {m + n}", "gcd:", "DUP", "JZ done", "SWAP", "OVER"]
    gcd += ["MOD", "JMP gcd", "done:", "POP", "PRINT"]
    order = [f"PUSH {n}", f"PUSH {m}", "PUSH 3", "ROT", "PRINT", "OVER", "OVER", "LT"]
    order += ["PRINT", "GT", "PRINT", f"PUSH {n}", "DUP", "EQ", "NEG", "PRINT"]
    divide = [f"PUSH -{m}", f"PUSH {n}", "OVER", "OVER", "DIV", "PRINT", "MOD", "PRINT"]
    divide += [
        f"PUSH {m}",
        f"PUSH {n - 2}",
        "DIV",
        "PRINT",
        "JMP 14",
        "PUSH 7",
        "PRINT",
    ]
    grow = [f"PUSH {m}", "grow:", "DUP", "MUL", "DUP", "PRINT", "JMP grow"]
    spin = [f"PUSH {n}", "PRINT", "spin:", "PUSH 1", "POP", "JMP spin"]
    program = list(pick(rng, [count, total, square, gcd, order, divide, grow, spin]))
    junk = ["POP", "SWAP", "RET", "LOAD q", "JMP 99", "JMP nowhere", "PUSH 0", "HALT"]
    junk += ["PRINT", "DUP", "ADD", "JZ 0", "NEG", "ROT"]
    roll = rng.random()
    if roll < 0.2:
        del program[some(rng, 0, len(program) - 1)]
    elif roll < 0.45:
        program[some(rng, 0, len(program) - 1)] = pick(rng, junk)
    elif roll < 0.55:
        program.insert(some(rng, 0, len(program)), pick(rng, junk))
    return program


def expression(rng, depth=0):
    def atom():
        roll = rng.random()
        if roll < 0.2 and depth < 2:
            return "(" + expression(rng, depth + 1) + ")"
        return str(some(rng, 0, 12)) if roll < 0.7 else pick(rng, "abc")

    terms = []
    for _ in range(some(rng, 1, 3)):
        term = "-" * (rng.random() < 0.2) + atom()
        if rng.random() < 0.25:
            term += "^" + pick(rng, ["0", "1", "2", "2", "3", "-1"])
        terms.append(term)
    text = terms[0]
    for term in terms[1:]:
        gap = " " * some(rng, 0, 1)
        text += gap + pick(rng, "+-*/%") + gap + term
    return text


def sums(rng):
    """An expression and its variables. Answers too long to print or send are drawn again."""
    while True:
        text = expression(rng)
        roll = rng.random()
        if roll < 0.12:
            at = some(rng, 0, len(text) - 1)
            text = text[:at] + text[at + 1 :]
        elif roll < 0.2:
            at = some(rng, 0, len(text))
            text = text[:at] + pick(rng, [")", "(", "$", "d", "+", "2 3"]) + text[at:]
        variables = {name: some(rng, -9, 9) for name in "abc"}
        answer = references.calculator(text, variables)
        if not isinstance(answer, int) or abs(answer) < 10**18:
            return text, variables


def ledger(rng):
    names = ["ann", "bo", "cy", "di"]
    commands = [f"open {name} {pick(rng, [0, 50, 100])}" for name in names[:3]]
    for _ in range(some(rng, 8, 18)):
        verb = pick(
            rng,
            ["open", "deposit", "withdraw", "withdraw", "transfer", "transfer"]
            + ["close", "freeze", "unfreeze", "interest", "undo", "undo", "audit"],
        )
        name, amount = pick(rng, names), pick(rng, [-5, 0, 10, 10, 25, 50, 100, 120])
        if verb == "transfer":
            commands.append(f"transfer {name} {pick(rng, names)} {amount}")
        elif verb == "interest":
            commands.append(f"interest {pick(rng, [0, 5, 10, 33])}")
        elif verb == "undo":
            commands.append("undo")
        elif verb in ("close", "freeze", "unfreeze", "audit"):
            commands.append(f"{verb} {name}")
        else:
            commands.append(f"{verb} {name} {amount}")
    return commands


def trading(rng):
    orders = []
    for number in range(1, some(rng, 5, 13)):
        roll = rng.random()
        if roll < 0.12 and number > 1:
            orders.append(["cancel", some(rng, 1, number)])
        elif roll < 0.24 and number > 1:
            amended = ["amend", some(rng, 1, number - 1)]
            orders.append([*amended, some(rng, 97, 103), some(rng, 1, 9)])
        else:
            kind = pick(
                rng, ["limit", "limit", "limit", "limit", "market", "ioc", "fok"]
            )
            price = 0 if kind == "market" else some(rng, 97, 103)
            trader, side = pick(rng, ["ann", "bo", "cy"]), pick(rng, ["buy", "sell"])
            orders.append([trader, kind, side, price, some(rng, 1, 9)])
    return orders


def sheet(rng):
    height, width = some(rng, 2, 4), some(rng, 2, 4)

    def name(spare=0):
        return chr(65 + some(rng, 0, width - 1 + spare)) + str(
            some(rng, 1, height + spare)
        )

    def term():
        roll = rng.random()
        if roll < 0.35:
            return str(some(rng, 0, 9))
        if roll < 0.8:
            return name(rng.random() < 0.1)
        left, top = some(rng, 0, width - 1), some(rng, 1, height)
        right = some(rng, left, width - 1 + (rng.random() < 0.1))
        bottom = some(rng, top, height)
        corners = f"{chr(65 + left)}{top}:{chr(65 + right)}{bottom}"
        return f"{pick(rng, ['SUM', 'MIN', 'MAX'])}({corners})"

    def cell():
        roll = rng.random()
        if roll < 0.15:
            return ""
        if roll < 0.6:
            return str(some(rng, -9, 20))
        text = "=" + term()
        for _ in range(some(rng, 0, 2)):
            text += pick(rng, "+-*/") + term()
        return text

    return [[cell() for _ in range(width)] for _ in range(height)]


def page(rng):
    words = ["tea", "R&D", "a < b", "**bold**", "*soft*", "`x<y`", "x > 1", "#3"]
    words += ["[docs](http://x.io/a)", "plain", "`run()`", "- no", "**two words**"]

    def phrase():
        return " ".join(pick(rng, words) for _ in range(some(rng, 1, 3)))

    lines = []
    for _ in range(some(rng, 2, 5)):
        block = pick(
            rng, ["heading", "text", "text", "bullet", "bullet", "table", "fence"]
        )
        if block == "heading":
            lines.append("#" * some(rng, 1, 6) + " " + phrase())
        elif block == "text":
            lines += [pick(rng, ["tea", "plain", "#no", "-x"]) + " " + phrase()]
            lines += [phrase() for _ in range(some(rng, 0, 1))]
        elif block == "bullet":
            depth = 0
            for _ in range(some(rng, 1, 5)):
                lines.append("  " * depth + "- " + phrase())
                depth = some(rng, 0, depth + 1)
        elif block == "table":
            width = some(rng, 1, 3)
            lines.append("| " + " | ".join(phrase() for _ in range(width)) + " |")
            lines.append("|" + "---|" * width)
            for _ in range(some(rng, 0, 2)):
                lines.append("| " + " | ".join(phrase() for _ in range(width)) + " |")
        else:
            lines += ["```", "if a < b && c:", "", "  - **x**", "```"][
                : some(rng, 3, 5)
            ]
            if lines[-1] != "```" and rng.random() < 0.7:
                lines.append("```")
        if rng.random() < 0.6 or block == "text":
            lines.append("")
    return lines


def table(rng):
    columns = ["id", "name", "score", "team"]
    rows = [
        [
            number,
            pick(rng, ["ada", "bob", "cy", "di"]),
            some(rng, 0, 6),
            pick(rng, ["red", "blue"]),
        ]
        for number in range(1, pick(rng, [0, 3, 4, 5, 6, 7, 7]) + 1)
    ]
    rng.shuffle(rows)

    def test():
        column = pick(rng, columns)
        sign = pick(rng, ["=", "!=", "<", "<=", ">", ">="])
        if column in ("id", "score"):
            return f"{column} {sign} {some(rng, 0, 6)}"
        value = pick(
            rng, ["ada", "bob", "cy", "di"] if column == "name" else ["red", "blue"]
        )
        return f"{column} {sign} '{value}'"

    roll = rng.random()
    if roll < 0.2:
        query = "SELECT *"
    elif roll < 0.65:
        count = some(rng, 1, 3)
        query = "SELECT " + ", ".join(pick(rng, columns) for _ in range(count))
    else:
        pool = [
            "COUNT(*)",
            "SUM(score)",
            "MIN(score)",
            "MAX(name)",
            "MAX(id)",
            "MIN(team)",
        ]
        query = "SELECT " + ", ".join(pick(rng, pool) for _ in range(some(rng, 1, 3)))
    query += " FROM players"
    if rng.random() < 0.75:
        query += " WHERE " + test()
        for _ in range(some(rng, 0, 2)):
            query += f" {pick(rng, ['AND', 'OR'])} " + test()
    if roll < 0.65:
        if rng.random() < 0.7:
            keys = [
                pick(rng, columns) + pick(rng, ["", " ASC", " DESC", " DESC"])
                for _ in range(some(rng, 1, 2))
            ]
            query += " ORDER BY " + ", ".join(keys)
        if rng.random() < 0.4:
            query += f" LIMIT {some(rng, 0, 4)}"
    return columns, [list(row) for row in rows], query


def floor(rng):
    height, width = some(rng, 5, 7), some(rng, 6, 9)
    stuff = "####$$$$ookkDD" + "." * 30
    grid = [
        [
            "#" if y in (0, height - 1) or x in (0, width - 1) else pick(rng, stuff)
            for x in range(width)
        ]
        for y in range(height)
    ]
    free = [(y, x) for y in range(height) for x in range(width) if grid[y][x] == "."]
    rng.shuffle(free)
    grid[free[0][0]][free[0][1]] = "@"
    if rng.random() < 0.5:
        for y, x in free[1:3]:
            grid[y][x] = "T"
    moves = "".join(pick(rng, "UDLR") for _ in range(some(rng, 8, 24)))
    return ["".join(row) for row in grid], moves


def field(rng):
    height, width = some(rng, 3, 6), some(rng, 3, 6)
    mines = [
        "".join("*" if rng.random() < 0.15 else "." for _ in range(width))
        for _ in range(height)
    ]
    cells = [(r, c) for r in range(height) for c in range(width)]
    armed = [cell for cell in cells if mines[cell[0]][cell[1]] == "*"]
    actions = []
    if rng.random() < 0.3:
        actions = [["open", r, c] for r, c in cells if (r, c) not in armed]
        rng.shuffle(actions)
        return mines, actions[: some(rng, len(actions) - 1, len(actions))]
    for _ in range(some(rng, 3, 10)):
        kind = pick(rng, ["open", "open", "open", "flag", "flag", "chord", "chord"])
        r, c = (
            pick(rng, armed)
            if kind == "flag" and armed and rng.random() < 0.7
            else pick(rng, cells)
        )
        actions.append([kind, r, c])
    return mines, actions


def figure(rng):
    number = some(rng, 0, 10 ** some(rng, 1, 15) - 1)
    number = pick(rng, [number, number, -number, number // 1000 * 1000, number % 100])
    spoken = [number, pick(rng, ["cardinal", "ordinal"])]
    return (references.number_words(spoken) if rng.random() < 0.5 else spoken,)


def script(rng):
    a, b, c = some(rng, 1, 9), some(rng, 1, 9), some(rng, -9, 9)
    pool = [
        f"(define fact (lambda (n) (if (< n 2) 1 (* n (fact (- n 1))))))\n(fact {a + c % 4})",
        f"(define fib (lambda (n) (cond ((< n 2) n) (else (+ (fib (- n 1)) (fib (- n 2)))))))\n(fib {a + 3})",
        f"(define make-adder (lambda (n) (lambda (x) (+ x n))))\n(define add (make-adder {c}))\n(add {b})",
        f"(define x {a})\n(define show (lambda () x))\n(let ((x {b})) (+ (* 10 x) (show)))",
        f"(define range (lambda (lo hi) (if (< lo hi) (cons lo (range (+ lo 1) hi)) (list))))\n(range {c} {c + a})",
        f"(define map (lambda (f items) (if (null? items) items (cons (f (car items)) (map f (cdr items))))))\n(map (lambda (v) (* v {c})) (quote ({a} {b} -1)))",
        f"(define total (lambda (items) (if (null? items) 0 (+ (car items) (total (cdr items))))))\n(total (list {a} {b} {c}))",
        f"(length (cdr (quote ({a} ({b} {c}) 4 ()))))\n(cons {a} (quote ({b} ({c}))))",
        f"(let ((p {a}) (q {b})) (cond ((> p q) (- p q)) ((= p q) 0) (else (/ q p))))",
        f"((lambda (f) (f (f {a}))) (lambda (n) (- (* n n) {b})))",
        f"(define k 1)\n(define get (lambda () k))\n(define k {a})\n(get)",
        f"(define y {a})\n(let ((y {b}) (z y)) (- (* y 100) z))",
        f"(list (/ {c} {a}) (% {c} {a}) (= {a} {b}) (null? (list)) (car (cdr (list {a} {b}))))",
        f"(define twice (lambda (f) (lambda (v) (f (f v)))))\n((twice (twice (lambda (v) (+ v {a})))) {c})",
    ]
    rng.shuffle(pool)
    return ("\n".join(pool[: some(rng, 2, 4)]),)


def position(rng):
    for _ in range(200):
        squares = [(r, f) for r in range(8) for f in range(8)]
        rng.shuffle(squares)
        placed = {squares[0]: "K", squares[1]: "k"}
        for at in squares[2 : some(rng, 5, 13)]:
            piece = pick(rng, "QRRBBNNPPPqrrbbnnppp")
            if piece in "Pp" and at[0] in (0, 7):
                piece = "N" if piece == "P" else "n"
            placed[at] = piece
        board = ["".join(placed.get((r, f), ".") for f in range(8)) for r in range(8)]
        white = bool(rng.random() < 0.5)
        own = [at for at, piece in placed.items() if piece.isupper() == white]
        names = {at: "abcdefgh"[at[1]] + str(8 - at[0]) for at in placed}
        foe = names[squares[1] if white else squares[0]]
        # the side to move may not already be able to take the other king
        if any(foe in references.chess_moves(board, names[at]) for at in own):
            continue
        square = names[pick(rng, own)]
        if references.chess_moves(board, square) or rng.random() < 0.15:
            return board, square
    raise RuntimeError("no quiet chess position found")


EXERCISES = {
    "stack-machine": Exercise(
        "`program` is a list of instructions for a stack machine that holds integers, run from index 0. "
        "PUSH n pushes n. POP drops the top, DUP copies it, SWAP exchanges the top two, OVER pushes a copy "
        "of the second item from the top, and ROT moves the third item from the top to the top. ADD, SUB, MUL, "
        "DIV and MOD pop b, then a, and push a op b, with DIV and MOD as Python's // and %. EQ, LT and GT pop b, "
        "then a, and push 1 when a == b, a < b or a > b, else 0. NEG negates the top. STORE x pops into variable "
        "x and LOAD x pushes it. PRINT pops a value and outputs it. JMP t jumps to t; JZ t and JNZ t pop a value "
        "and jump when it is zero or nonzero. CALL t remembers the index after itself and jumps to t; RET jumps "
        "to the most recently remembered index and forgets it. A target t is a label or an index: a line like "
        "`loop:` is a label standing for its own index and does nothing when run. HALT stops, as does reaching "
        'index len(program). Return the list of outputs. On an error, append the string "error" and stop. '
        "Errors are: too few items on the stack, loading an unset variable, RET with nothing remembered, "
        "division or modulo by zero, a jump that is taken to a target that is neither a label nor an index from "
        "0 to len(program), a result of ADD, SUB or MUL above 10**9 in absolute value, and running a 1001st "
        "line (labels and HALT count as lines run).",
        (
            [
                "PUSH 3",
                "loop:",
                "DUP",
                "PRINT",
                "PUSH 1",
                "SUB",
                "DUP",
                "JNZ loop",
                "ADD",
            ],
        ),
        references.stack_machine,
        lambda rng: (machine(rng),),
    ),
    "calculator": Exercise(
        "Evaluate the arithmetic `expression` and return an integer. It is made of non-negative integer "
        "literals, single lowercase letters naming entries of the dict `variables`, parentheses, spaces "
        "(which only separate), unary minus, and the binary operators + - * / % ^. From loosest to tightest "
        "binding: + and -, then * / and %, then unary minus, then ^. Binary operators group left to right, "
        "except ^, which groups right to left and whose exponent may itself start with a unary minus, so -2^2 "
        "is -4 and 2^-1 has the exponent -1. / and % are Python's // and %, ^ is **, and 0^0 is 1. Return the "
        'string "error" for a letter missing from `variables`, division or modulo by zero, a negative '
        "exponent, any other character, or text that is not a well-formed expression.",
        ("-2^2 + 3*(a - 1) % 4", {"a": 6}),
        references.calculator,
        lambda rng: sums(rng),
    ),
    "bank": Exercise(
        "`commands` is a list of strings acting on bank accounts; no account exists at the start. `open A n` "
        "opens account A with balance n, which may be 0. `deposit A n` and `withdraw A n` add to or take from "
        "A. `transfer A B n` moves n from A to B. `freeze A` and `unfreeze A` freeze or release A: a frozen "
        "account cannot be withdrawn from, transferred from, closed or paid interest, but can still receive "
        "money. `close A` removes A, and the name can be opened again later. `interest p` adds p percent of "
        "its balance, rounded down, to every account that is not frozen, and is always accepted. `undo` "
        "cancels the most recent accepted command that has not been cancelled yet, putting every account "
        "back exactly as it was just before that command; undo commands themselves are never cancelled. A "
        "command is rejected and changes nothing when it names an account that does not exist (or, for open, "
        "one that does), when n is negative for open or not positive for deposit, withdraw and transfer, when "
        "a withdrawal or transfer exceeds the balance or comes from a frozen account, when a transfer is from "
        "an account to itself, when close is used on a frozen account or one with money in it, when freeze "
        "or unfreeze would change nothing, when undo has nothing to cancel, or when its first word is none "
        "of these. Return [accounts, rejected]: the existing accounts as [name, balance] sorted by name, and "
        "the number of rejected commands.",
        (
            [
                "open ann 100",
                "open bo 0",
                "transfer ann bo 30",
                "freeze ann",
                "withdraw ann 5",
                "interest 10",
                "undo",
                "close bo",
            ],
        ),
        references.bank,
        lambda rng: (ledger(rng),),
    ),
    "order-book": Exercise(
        "`orders` is a list of orders for one stock, numbered from 1 in list order. A new order is "
        '[trader, kind, side, price, quantity], with side "buy" or "sell" and kind "limit", "market", '
        '"ioc" or "fok". An incoming buy trades with resting sells priced at or below its price, cheapest '
        "first; an incoming sell trades with resting buys priced at or above its price, dearest first. At the "
        "same price the order that has rested longest goes first. A market order ignores price and trades "
        "with any resting order of the other side. An order never trades with a resting order of the same "
        "trader: those are passed over and stay. Each trade is for the smaller of the two remaining "
        "quantities, at the resting order's price, and is recorded as [buy number, sell number, price, "
        "quantity]. A resting order with nothing left is removed. What is left of an incoming limit order "
        "rests in the book; what is left of a market or ioc order is dropped. A fok order trades only if its "
        'whole quantity can be filled at once, and otherwise does nothing. ["cancel", number] removes that '
        'resting order. ["amend", number, price, quantity] gives that resting order a new price and remaining '
        "quantity: it keeps its number, trader and side, counts as having just arrived, and then trades as an "
        "incoming limit order would. Cancelling or amending an order that is not resting does nothing. Return "
        "[trades, book]: the trades in the order they happened, and the resting orders as [number, side, "
        "price, remaining quantity] sorted by number.",
        (
            [
                ["ann", "limit", "sell", 101, 5],
                ["bo", "limit", "sell", 100, 2],
                ["ann", "limit", "buy", 101, 4],
                ["cy", "fok", "buy", 101, 9],
                ["amend", 3, 99, 1],
                ["cy", "market", "sell", 0, 3],
            ],
        ),
        references.order_book,
        lambda rng: (trading(rng),),
    ),
    "spreadsheet": Exercise(
        "`cells` is a rectangular list of rows of strings, at most 9 rows and 26 columns: column letters run "
        "A, B, ... from the left and row numbers 1, 2, ... from the top, so B3 is the second string of the "
        "third row. A cell is an empty string, an integer such as -4, or a formula starting with =. A formula "
        "has no spaces and is one or more terms joined by + - * /, where * and / bind tighter than + and - "
        "and all group left to right; / is Python's //. A term is a non-negative integer, a cell such as B3, "
        "or SUM, MIN or MAX of a rectangle of cells given by its top left and bottom right corners, as in "
        "SUM(A1:B2). An empty cell counts as 0 everywhere. Return the grid of values in the same shape. "
        'Instead of an integer a cell may get an error string: "#REF" when it names a cell outside the grid, '
        'including any part of a rectangle; "#DIV/0" when the term right after a / is 0; "#CYCLE" when it '
        "uses itself, directly or through other cells; and a cell using a cell that has an error gets that "
        'same error. When more than one error applies to a cell, "#CYCLE" wins over "#REF", which wins '
        'over "#DIV/0".',
        ([["2", "=A1*3+B2", "=SUM(A1:B2)/A2"], ["", "=MAX(A1:A2)-7", "=C2+1"]],),
        references.spreadsheet,
        lambda rng: (sheet(rng),),
    ),
    "markdown": Exercise(
        "Convert the list of text `lines` to HTML and return the blocks joined by newlines. A line of exactly "
        "``` opens a code block that runs to the next such line or to the end: <pre>, the lines between "
        "joined by newlines with only the escaping below applied, </pre>. Otherwise a line of 1 to 6 # "
        "characters and then a space is a heading, <h3>text</h3> for three. A run of lines that start with "
        'zero or more pairs of spaces and then "- " is one bullet list: <ul><li>text</li>...</ul> with '
        "nothing between the tags; an item indented one pair further than the item before it opens a "
        "nested <ul> at the end of that item, inside its <li>, and items never jump more than one level "
        "deeper. A run of lines that start with | is a table, <table><tr><th>cell</th>...</tr>"
        "<tr><td>cell</td>...</tr>...</table>: cells are split on | and stripped of spaces, the first line "
        "holds the <th> cells, the second line is a divider that is skipped, and every later line is a row "
        "of <td> cells. Lines that are empty only separate blocks. A run of any other lines is a paragraph: "
        "<p>, the lines joined by single spaces, </p>. In headings, list items, cells and paragraphs, first "
        "replace & < > with &amp; &lt; &gt;, then turn `code` into <code>code</code>, **bold** into "
        '<strong>bold</strong>, *soft* into <em>soft</em> and [text](url) into <a href="url">text</a>. '
        "These markers always come in complete pairs and are never nested inside one another.",
        (
            [
                "# Tea & *milk*",
                "- hot",
                "  - `a<b`",
                "- cold",
                "see [docs](http://x.io)",
                "now",
                "",
                "| a | b |",
                "|---|---|",
                "| 1 | **2** |",
            ],
        ),
        references.markdown,
        lambda rng: (page(rng),),
    ),
    "query": Exercise(
        "Run the SQL-like `query` over a table whose column names are `columns` and whose `rows` are lists of "
        "integers and strings, and return a list of rows as lists. The query is `SELECT items FROM name`, "
        "then optionally `WHERE tests`, then optionally `ORDER BY keys`, then optionally `LIMIT n`, with the "
        "keywords in capitals and everything separated by spaces, apart from the commas, which follow a word "
        "directly. The table name is ignored. Items are *, meaning every column, or column names separated by "
        "commas, or aggregates separated by commas: COUNT(*), SUM(column), MIN(column), MAX(column). A test "
        "is `column sign literal` with sign one of = != < <= > >= and a literal that is an integer or text "
        "in single quotes without spaces, always of the column's type; text compares as Python strings do. "
        "Tests are joined by AND and OR, with AND binding tighter and no parentheses. WHERE keeps the rows "
        "that pass. ORDER BY sorts them by the keys in turn, each a column name optionally followed by ASC "
        "or DESC (ascending when neither); rows equal on every key keep their original order. LIMIT keeps "
        "the first n. Column items give one row per kept row, with the named columns in the order asked, "
        "repeats included. Aggregates give a single row over the kept rows: with no rows COUNT and SUM are 0 "
        "and MIN and MAX are None.",
        (
            ["id", "name", "score"],
            [[1, "ada", 5], [2, "bob", 3], [3, "cy", 5], [4, "di", 1]],
            "SELECT name, id FROM players WHERE score > 4 OR name = 'di' AND id < 9 ORDER BY score DESC, name DESC LIMIT 2",
        ),
        references.query_rows,
        lambda rng: table(rng),
    ),
    "warehouse": Exercise(
        "`grid` is a list of equally long strings showing a warehouse walled in by # on every edge: # is a "
        "wall, . floor, @ the robot (standing on floor), $ a crate, o a hole, k a key, D a locked door and T "
        "a teleport pad, of which there are none or two. `moves` is a string of U, D, L and R: up, down, "
        "left, right, one square at a time. A move into a wall does nothing. The robot walks onto floor. It "
        "picks up a key by stepping on it, leaving floor. Stepping into a door uses up one held key and "
        "turns the door into floor; with no key the move does nothing. Stepping onto a pad moves the robot "
        "to the other pad in the same move, where it stays; pads never disappear. Stepping into a crate "
        "pushes it one square on, and a second crate directly behind it is pushed along too. The push "
        "happens only if the square beyond the last crate is floor or a hole; a crate pushed into a hole "
        "disappears and the hole becomes floor. Three or more crates in a row, or anything else beyond the "
        "last crate, block the move. Stepping into a hole ends everything: the robot is gone, the hole "
        "stays, and later moves are ignored. Return [grid, steps, keys]: the final grid in the same form, "
        "with @ drawn where the robot stands unless it fell; the number of moves that were not blocked; and "
        "the number of keys still held.",
        (["########", "#@$$o.T#", "#k.D...#", "#T..$$$#", "########"], "RRDLDRRRURL"),
        references.warehouse,
        lambda rng: floor(rng),
    ),
    "minesweeper": Exercise(
        "`mines` is a list of equally long strings where * is a mine and . is not. Every cell starts hidden. "
        '`actions` is a list of [kind, row, column], counting from 0 at the top left. "open" on a hidden '
        "cell without a flag reveals it. Revealing a mine loses the game. Revealing a cell with no mines "
        "among its up to eight neighbours also reveals every hidden neighbour without a flag, and so on "
        'from each of those. "flag" puts a flag on a hidden cell or takes it off again. "chord" on a '
        "revealed cell whose number of neighbouring mines equals its number of neighbouring flags opens "
        "every hidden neighbour without a flag, all of them even if one is a mine. Any other action does "
        "nothing. The game is won as soon as an action leaves every cell that is not a mine revealed "
        "without having lost. Once the game is won or lost the remaining actions are ignored. Return "
        '[status, board] with status "won", "lost" or "playing" and board as strings in the shape of '
        "`mines`. A cell with a flag is F, or X if the game is lost and it is not a mine. Otherwise it "
        "is * for every mine once the game is lost, its number of neighbouring mines as a digit if it is "
        "revealed, and # if it is still hidden.",
        (
            ["..*.", "....", "*..."],
            [["flag", 0, 2], ["open", 2, 3], ["flag", 2, 1], ["chord", 1, 1]],
        ),
        references.minesweeper,
        lambda rng: field(rng),
    ),
    "number-words": Exercise(
        "Convert between integers and English words. When `value` is a list [n, style] with abs(n) below "
        '10**15, return n in words: "minus" first when negative; "zero" for 0; hyphens joining tens and '
        'ones as in forty-two; no "and"; groups of three digits followed by thousand, million, billion, '
        'trillion; single spaces between words, as in "minus one million two hundred three thousand '
        'seventeen". With style "cardinal" that is the answer. With style "ordinal" the last word, or '
        "the part after its hyphen, takes its ordinal form: first, second, third, fifth, eighth, ninth, "
        'twelfth, -ieth in place of -y, and otherwise th added, as in "forty-second", "one hundredth", '
        '"zeroth" and "two millionth". When `value` is a string in either form, return the integer it '
        "names.",
        ([-1203017, "ordinal"],),
        references.number_words,
        figure,
    ),
    "lisp": Exercise(
        "`source` is a program in a small Lisp: expressions made of integers such as -3, names and "
        "parenthesised lists, separated by whitespace. Evaluate the top-level expressions in order and "
        "return the list of their values, leaving out those of the form (define name e), which evaluate e "
        "and bind the name globally, replacing any earlier global of that name; define appears only at top "
        "level. An integer is itself. A name is its value in the innermost enclosing scope that binds it. "
        "(quote x) is x unevaluated, where x is an integer or a possibly nested list of integers, a list "
        "being a Python list. (if c a b) is a when c is not 0 and b otherwise. (cond (c1 e1) (c2 e2) ... "
        "(else e)) is the e of the first c that is not 0. Only the chosen branch is evaluated. (lambda "
        "(p1 p2 ...) body) is a function that remembers the scope it was made in; calling it evaluates "
        "body with the parameters bound in a new scope inside that one. (let ((n1 e1) (n2 e2) ...) body) "
        "evaluates every e in the surrounding scope and then body with those names bound. Any other list "
        "is a call: the value of its first item applied to the values of the rest. Built in are + - * / % "
        "on two integers, with / and % as Python's // and %; = < > on two integers, giving 1 or 0; list, "
        "of any number of values; car, the first item of a list; cdr, the list without its first item; "
        "cons, of an item and a list, the list with the item put in front; null?, 1 for the empty list "
        "and 0 otherwise; and length. Every value to return is an integer or a list.",
        (
            "(define x 5)\n(define add (lambda (n) (lambda (v) (+ v n))))\n(let ((x 2) (y x)) ((add x) y))\n(cons (% -7 3) (quote (4 (6))))",
        ),
        references.lisp,
        script,
    ),
    "chess-moves": Exercise(
        "`board` is a chess position as eight strings of eight characters, rank 8 first and files a to h "
        "from the left: KQRBNP are White's king, queen, rook, bishop, knight and pawn, kqrbnp are Black's, "
        "and . is empty. White's pawns move toward rank 8 and Black's toward rank 1. `square`, such as "
        '"e2", holds a piece. Return the sorted list of squares that piece can legally move to. Pieces '
        "move as in chess and may capture enemy pieces; a pawn moves one square forward onto an empty "
        "square, two from its starting rank (2 for White, 7 for Black) when both squares are empty, and "
        "captures one square diagonally forward. There is no castling and no en passant, and a pawn "
        "reaching the last rank just moves there. A move is legal only if the mover's own king is not "
        "attacked after it. Each side has exactly one king.",
        (
            [
                "....k...",
                "........",
                "........",
                "....r...",
                "........",
                "...p....",
                "....R...",
                "....K..R",
            ],
            "e2",
        ),
        references.chess_moves,
        lambda rng: position(rng),
    ),
}
