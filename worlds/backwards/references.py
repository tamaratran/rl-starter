"""Reference answers. Each is one self-contained function, so its source alone is a valid submission."""


def stack_machine(program):
    labels = {line[:-1]: at for at, line in enumerate(program) if line.endswith(":")}
    binary = {
        "ADD": lambda a, b: a + b,
        "SUB": lambda a, b: a - b,
        "MUL": lambda a, b: a * b,
        "DIV": lambda a, b: a // b,
        "MOD": lambda a, b: a % b,
        "EQ": lambda a, b: int(a == b),
        "LT": lambda a, b: int(a < b),
        "GT": lambda a, b: int(a > b),
    }
    stack, memory, calls, printed = [], {}, [], []

    def target(text):
        at = labels[text] if text in labels else int(text)
        if not 0 <= at <= len(program):
            raise IndexError
        return at

    at = steps = 0
    try:
        while at < len(program):
            steps += 1
            if steps > 1000:
                raise OverflowError
            name, *rest = program[at].split()
            at += 1
            if name == "PUSH":
                stack.append(int(rest[0]))
            elif name == "POP":
                stack.pop()
            elif name == "DUP":
                stack.append(stack[-1])
            elif name == "OVER":
                stack.append(stack[-2])
            elif name == "SWAP":
                b, a = stack.pop(), stack.pop()
                stack += [b, a]
            elif name == "ROT":
                stack.append(stack.pop(-3))
            elif name in binary:
                b, a = stack.pop(), stack.pop()
                value = binary[name](a, b)
                if abs(value) > 10**9:
                    raise OverflowError
                stack.append(value)
            elif name == "NEG":
                stack.append(-stack.pop())
            elif name == "STORE":
                memory[rest[0]] = stack.pop()
            elif name == "LOAD":
                stack.append(memory[rest[0]])
            elif name == "PRINT":
                printed.append(stack.pop())
            elif name == "JMP":
                at = target(rest[0])
            elif name in ("JZ", "JNZ"):
                if (stack.pop() == 0) == (name == "JZ"):
                    at = target(rest[0])
            elif name == "CALL":
                calls.append(at)
                at = target(rest[0])
            elif name == "RET":
                at = calls.pop()
            elif name == "HALT":
                break
    except (IndexError, KeyError, ValueError, ZeroDivisionError, OverflowError):
        printed.append("error")
    return printed


def calculator(expression, variables):
    tokens, at = [], 0
    while at < len(expression):
        char = expression[at]
        if char.isdigit():
            end = at
            while end < len(expression) and expression[end].isdigit():
                end += 1
            tokens.append(int(expression[at:end]))
            at = end
            continue
        if char in "+-*/%^()" or "a" <= char <= "z":
            tokens.append(char)
        elif char != " ":
            return "error"
        at += 1
    at = 0

    def peek():
        return tokens[at] if at < len(tokens) else None

    def take():
        nonlocal at
        at += 1
        return tokens[at - 1]

    def atom():
        token = take() if at < len(tokens) else None
        if type(token) is int:
            return token
        if token == "(":
            value = total()
            if peek() != ")":
                raise ValueError
            take()
            return value
        if token is None or token in "+-*/%^()":
            raise ValueError
        return variables[token]

    def power():
        base = atom()
        if peek() != "^":
            return base
        take()
        exponent = unary()
        if exponent < 0:
            raise ValueError
        return base**exponent

    def unary():
        if peek() == "-":
            take()
            return -unary()
        return power()

    def product():
        value = unary()
        while peek() in ("*", "/", "%"):
            sign, other = take(), unary()
            value = (
                value * other
                if sign == "*"
                else value // other
                if sign == "/"
                else value % other
            )
        return value

    def total():
        value = product()
        while peek() in ("+", "-"):
            value = value + product() if take() == "+" else value - product()
        return value

    try:
        value = total()
        if at != len(tokens):
            raise ValueError
    except (ValueError, KeyError, ZeroDivisionError):
        return "error"
    return value


def bank(commands):
    balances, frozen, history, rejected = {}, set(), [], 0
    for command in commands:
        verb, *args = command.split()
        if verb == "undo":
            if history:
                balances, frozen = history.pop()
            else:
                rejected += 1
            continue
        before = (dict(balances), set(frozen))
        name = args[0]
        amount = int(args[-1]) if args[-1].lstrip("-").isdigit() else 0
        ok = False
        if verb == "open":
            ok = name not in balances and amount >= 0
            if ok:
                balances[name] = amount
        elif verb == "interest":
            ok = True
            for owner in balances:
                if owner not in frozen:
                    balances[owner] += balances[owner] * amount // 100
        elif name not in balances:
            ok = False
        elif verb == "deposit":
            ok = amount > 0
            if ok:
                balances[name] += amount
        elif verb == "withdraw":
            ok = name not in frozen and 0 < amount <= balances[name]
            if ok:
                balances[name] -= amount
        elif verb == "transfer":
            other = args[1]
            ok = (
                other in balances
                and other != name
                and name not in frozen
                and 0 < amount <= balances[name]
            )
            if ok:
                balances[name] -= amount
                balances[other] += amount
        elif verb == "close":
            ok = balances[name] == 0 and name not in frozen
            if ok:
                del balances[name]
        elif verb == "freeze":
            ok = name not in frozen
            frozen.add(name)
        elif verb == "unfreeze":
            ok = name in frozen
            frozen.discard(name)
        if ok:
            history.append(before)
        else:
            rejected += 1
    return [[[name, balances[name]] for name in sorted(balances)], rejected]


def order_book(orders):
    book, trades, clock = {}, [], 0

    def place(number, trader, kind, side, price, quantity):
        nonlocal clock

        def crosses(rest):
            if rest["side"] == side or rest["trader"] == trader:
                return False
            if kind == "market":
                return True
            return rest["price"] <= price if side == "buy" else rest["price"] >= price

        matches = sorted(
            (key for key, rest in book.items() if crosses(rest)),
            key=lambda key: (
                book[key]["price"] if side == "buy" else -book[key]["price"],
                book[key]["time"],
            ),
        )
        if kind == "fok" and sum(book[key]["left"] for key in matches) < quantity:
            return
        for key in matches:
            if quantity == 0:
                break
            rest = book[key]
            traded = min(quantity, rest["left"])
            pair = [number, key] if side == "buy" else [key, number]
            trades.append([*pair, rest["price"], traded])
            quantity -= traded
            rest["left"] -= traded
            if rest["left"] == 0:
                del book[key]
        if kind == "limit" and quantity:
            clock += 1
            book[number] = {
                "trader": trader,
                "side": side,
                "price": price,
                "left": quantity,
                "time": clock,
            }

    for number, order in enumerate(orders, 1):
        if order[0] == "cancel":
            book.pop(order[1], None)
        elif order[0] == "amend":
            if order[1] in book:
                old = book.pop(order[1])
                place(order[1], old["trader"], "limit", old["side"], order[2], order[3])
        else:
            place(number, *order)
    rows = [[key, r["side"], r["price"], r["left"]] for key, r in book.items()]
    return [trades, sorted(rows)]


def spreadsheet(cells):
    import re

    height, width = len(cells), len(cells[0])
    rank = ["#DIV/0", "#REF", "#CYCLE"]
    done, active = {}, set()

    def cell(name):
        column, row = ord(name[0]) - 65, int(name[1:]) - 1
        if not (0 <= column < width and 0 <= row < height):
            return "#REF"
        if (row, column) in active:
            return "#CYCLE"
        if (row, column) not in done:
            active.add((row, column))
            done[row, column] = evaluate(cells[row][column])
            active.discard((row, column))
        return done[row, column]

    def term(token):
        if token[0].isdigit():
            return int(token)
        if "(" not in token:
            return cell(token)
        name, first, last = re.match(r"(\w+)\((\w+):(\w+)\)", token).groups()
        picked = [
            cell(chr(column) + str(row))
            for row in range(int(first[1:]), int(last[1:]) + 1)
            for column in range(ord(first[0]), ord(last[0]) + 1)
        ]
        bad = [value for value in picked if isinstance(value, str)]
        if bad:
            return max(bad, key=rank.index)
        return {"SUM": sum, "MIN": min, "MAX": max}[name](picked)

    def evaluate(text):
        if not text.startswith("="):
            return int(text) if text else 0
        tokens = re.findall(r"[A-Z]+\(\w+:\w+\)|[A-Z]\d+|\d+|[-+*/]", text)
        values, signs = [term(token) for token in tokens[::2]], tokens[1::2]
        errors = {value for value in values if isinstance(value, str)}
        for sign, value in zip(signs, values[1:]):
            if sign == "/" and value == 0:
                errors.add("#DIV/0")
        if errors:
            return max(errors, key=rank.index)
        terms = [[1, values[0]]]
        for sign, value in zip(signs, values[1:]):
            if sign == "*":
                terms[-1][1] *= value
            elif sign == "/":
                terms[-1][1] //= value
            else:
                terms.append([1 if sign == "+" else -1, value])
        return sum(way * value for way, value in terms)

    return [
        [cell(chr(65 + column) + str(row + 1)) for column in range(width)]
        for row in range(height)
    ]


def markdown(lines):
    import re

    def inline(text):
        text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
        text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
        text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
        return re.sub(r"\[(.+?)\]\((.+?)\)", r'<a href="\2">\1</a>', text)

    def bullets(items, depth):
        html, at = "<ul>", 0
        while at < len(items):
            end = at + 1
            while end < len(items) and items[end][0] > depth:
                end += 1
            html += "<li>" + inline(items[at][1])
            if end > at + 1:
                html += bullets(items[at + 1 : end], depth + 1)
            html += "</li>"
            at = end
        return html + "</ul>"

    def kind(line):
        if line == "```":
            return "fence"
        if re.match(r"#{1,6} ", line):
            return "heading"
        if re.match(r"(  )*- ", line):
            return "bullet"
        if line.startswith("|"):
            return "table"
        return "text" if line.strip() else "blank"

    blocks, at = [], 0
    while at < len(lines):
        line, what = lines[at], kind(lines[at])
        end = at + 1
        if what == "fence":
            while end < len(lines) and lines[end] != "```":
                end += 1
            body = "\n".join(lines[at + 1 : end])
            body = body.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            blocks.append("<pre>" + body + "</pre>")
            end += 1
        elif what == "heading":
            level = len(line) - len(line.lstrip("#"))
            blocks.append(f"<h{level}>{inline(line[level + 1 :])}</h{level}>")
        elif what != "blank":
            while end < len(lines) and kind(lines[end]) == what:
                end += 1
            run = lines[at:end]
            if what == "text":
                blocks.append("<p>" + inline(" ".join(run)) + "</p>")
            elif what == "bullet":
                items = [
                    ((len(r) - len(r.lstrip(" "))) // 2, r.lstrip(" ")[2:]) for r in run
                ]
                blocks.append(bullets(items, 0))
            else:
                html = "<table>"
                for row, tag in zip([run[0], *run[2:]], ["th"] + ["td"] * len(run)):
                    parts = [part.strip() for part in row.strip("|").split("|")]
                    html += "<tr>"
                    html += "".join(f"<{tag}>{inline(p)}</{tag}>" for p in parts)
                    html += "</tr>"
                blocks.append(html + "</table>")
        at = end
    return "\n".join(blocks)


def query_rows(columns, rows, query):
    words = query.replace(",", " , ").split()
    marks = ("SELECT", "FROM", "WHERE", "ORDER", "LIMIT")

    def part(name):
        if name not in words:
            return []
        start = words.index(name) + 1
        end = start
        while end < len(words) and words[end] not in marks:
            end += 1
        return words[start:end]

    def split(tokens, mark):
        groups = [[]]
        for token in tokens:
            if token == mark:
                groups.append([])
            else:
                groups[-1].append(token)
        return groups

    def holds(row, test):
        column, sign, literal = test
        value = row[columns.index(column)]
        want = literal[1:-1] if literal[0] == "'" else int(literal)
        if sign == "=":
            return value == want
        if sign == "!=":
            return value != want
        if sign in ("<", "<="):
            return value < want or (sign == "<=" and value == want)
        return value > want or (sign == ">=" and value == want)

    kept = list(rows)
    if part("WHERE"):
        choices = [split(group, "AND") for group in split(part("WHERE"), "OR")]
        kept = [
            row
            for row in kept
            if any(all(holds(row, test) for test in tests) for tests in choices)
        ]
    for key in reversed(split(part("ORDER")[1:], ",")):
        if key:
            at = columns.index(key[0])
            kept.sort(key=lambda row: row[at], reverse=key[-1] == "DESC")
    if part("LIMIT"):
        kept = kept[: int(part("LIMIT")[0])]
    items = [word for word in part("SELECT") if word != ","]
    if items == ["*"]:
        return [list(row) for row in kept]
    if "(" not in items[0]:
        return [[row[columns.index(item)] for item in items] for row in kept]
    summary = []
    for item in items:
        name, column = item[:-1].split("(")
        if name == "COUNT":
            summary.append(len(kept))
            continue
        values = [row[columns.index(column)] for row in kept]
        if name == "SUM":
            summary.append(sum(values))
        else:
            summary.append((min if name == "MIN" else max)(values) if values else None)
    return [summary]


def warehouse(grid, moves):
    cells = [list(row) for row in grid]
    spots = {(y, x): char for y, row in enumerate(cells) for x, char in enumerate(row)}
    r, c = next(at for at, char in spots.items() if char == "@")
    pads = [at for at, char in spots.items() if char == "T"]
    cells[r][c] = "."
    keys = steps = 0
    fallen = False
    for move in moves:
        dr, dc = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}[move]
        y, x = r + dr, c + dc
        ahead = cells[y][x]
        if ahead == "#":
            continue
        if ahead == "D":
            if not keys:
                continue
            keys -= 1
            cells[y][x] = "."
        elif ahead == "$":
            far = 1
            while cells[y + far * dr][x + far * dc] == "$":
                far += 1
            end = cells[y + far * dr][x + far * dc]
            if far > 2 or end not in ".o":
                continue
            cells[y + far * dr][x + far * dc] = "$" if end == "." else "."
            cells[y][x] = "."
        elif ahead == "k":
            keys += 1
            cells[y][x] = "."
        steps += 1
        if ahead == "o":
            fallen = True
            break
        r, c = y, x
        if ahead == "T" and len(pads) == 2:
            r, c = pads[1] if (y, x) == pads[0] else pads[0]
    if not fallen:
        cells[r][c] = "@"
    return [["".join(row) for row in cells], steps, keys]


def minesweeper(mines, actions):
    height, width = len(mines), len(mines[0])
    shown, flags, status = set(), set(), "playing"
    safe = sum(row.count(".") for row in mines)

    def around(r, c):
        return [
            (r + dr, c + dc)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if (dr or dc) and 0 <= r + dr < height and 0 <= c + dc < width
        ]

    def count(r, c):
        return sum(mines[y][x] == "*" for y, x in around(r, c))

    def reveal(cell):
        nonlocal status
        queue = [cell]
        while queue:
            r, c = queue.pop()
            if (r, c) in shown or (r, c) in flags:
                continue
            shown.add((r, c))
            if mines[r][c] == "*":
                status = "lost"
            elif count(r, c) == 0:
                queue += around(r, c)

    for kind, r, c in actions:
        if status != "playing":
            break
        if kind == "flag":
            if (r, c) not in shown:
                flags ^= {(r, c)}
        elif kind == "open":
            reveal((r, c))
        elif (r, c) in shown:
            near = around(r, c)
            if count(r, c) == sum(cell in flags for cell in near):
                for cell in near:
                    reveal(cell)
        if status == "playing" and len(shown) == safe:
            status = "won"
    board = []
    for r in range(height):
        row = ""
        for c in range(width):
            mine = mines[r][c] == "*"
            if (r, c) in flags:
                row += "X" if status == "lost" and not mine else "F"
            elif mine and status == "lost":
                row += "*"
            elif (r, c) in shown:
                row += str(count(r, c))
            else:
                row += "#"
        board.append(row)
    return [status, board]


def number_words(value):
    ones = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ]
    tens = [
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
    ]
    scales = ["", "thousand", "million", "billion", "trillion"]
    ordinals = {"one": "first", "two": "second", "three": "third", "five": "fifth"}
    ordinals |= {"eight": "eighth", "nine": "ninth", "twelve": "twelfth"}

    def group(n):
        words = []
        if n >= 100:
            words += [ones[n // 100], "hundred"]
            n %= 100
        if n >= 20:
            words.append(tens[n // 10 - 2] + ("-" + ones[n % 10] if n % 10 else ""))
        elif n:
            words.append(ones[n])
        return words

    def ordinal(word):
        if word in ordinals:
            return ordinals[word]
        return word[:-1] + "ieth" if word.endswith("y") else word + "th"

    if isinstance(value, list):
        number, words = abs(value[0]), []
        for power in range(len(scales) - 1, -1, -1):
            part = number // 1000**power % 1000
            if part:
                words += group(part) + [scales[power]] * (power > 0)
        words = words or ["zero"]
        if value[1] == "ordinal":
            head, _, tail = words[-1].rpartition("-")
            words[-1] = head + "-" * bool(head) + ordinal(tail)
        return " ".join(["minus"] * (value[0] < 0) + words)
    back = {ordinal(word): word for word in ones + tens + scales[1:] + ["hundred"]}
    words = [back.get(word, word) for word in value.replace("-", " ").split()]
    total = current = 0
    for word in words:
        if word in ones:
            current += ones.index(word)
        elif word in tens:
            current += 10 * (tens.index(word) + 2)
        elif word == "hundred":
            current *= 100
        elif word != "minus":
            total += current * 1000 ** scales.index(word)
            current = 0
    return -(total + current) if words[0] == "minus" else total + current


def lisp(source):
    tokens = source.replace("(", " ( ").replace(")", " ) ").split()

    def read(at):
        token = tokens[at]
        if token != "(":
            try:
                return int(token), at + 1
            except ValueError:
                return token, at + 1
        items, at = [], at + 1
        while tokens[at] != ")":
            item, at = read(at)
            items.append(item)
        return items, at + 1

    scope = {
        "+": lambda a, b: a + b,
        "-": lambda a, b: a - b,
        "*": lambda a, b: a * b,
        "/": lambda a, b: a // b,
        "%": lambda a, b: a % b,
        "=": lambda a, b: int(a == b),
        "<": lambda a, b: int(a < b),
        ">": lambda a, b: int(a > b),
        "list": lambda *items: list(items),
        "car": lambda items: items[0],
        "cdr": lambda items: items[1:],
        "cons": lambda item, items: [item, *items],
        "null?": lambda items: int(items == []),
        "length": len,
    }
    top = (scope, None)

    def evaluate(node, frame):
        if isinstance(node, int):
            return node
        if isinstance(node, str):
            while node not in frame[0]:
                frame = frame[1]
            return frame[0][node]
        head = node[0]
        if head == "quote":
            return node[1]
        if head == "if":
            branch = node[2] if evaluate(node[1], frame) != 0 else node[3]
            return evaluate(branch, frame)
        if head == "cond":
            for test, result in node[1:]:
                if test == "else" or evaluate(test, frame) != 0:
                    return evaluate(result, frame)
        if head == "lambda":
            return (node[1], node[2], frame)
        if head == "let":
            names = {name: evaluate(value, frame) for name, value in node[1]}
            return evaluate(node[2], (names, frame))
        function, *args = [evaluate(item, frame) for item in node]
        if callable(function):
            return function(*args)
        names, body, home = function
        return evaluate(body, (dict(zip(names, args)), home))

    values, at = [], 0
    while at < len(tokens):
        node, at = read(at)
        if isinstance(node, list) and node[0] == "define":
            scope[node[1]] = evaluate(node[2], top)
        else:
            values.append(evaluate(node, top))
    return values


def chess_moves(board, square):
    start = (8 - int(square[1]), ord(square[0]) - 97)
    pieces = {
        (r, f): board[r][f] for r in range(8) for f in range(8) if board[r][f] != "."
    }
    white = pieces[start].isupper()
    straight = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    diagonal = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    jumps = [(a, b) for a in (-2, -1, 1, 2) for b in (-2, -1, 1, 2) if abs(a) != abs(b)]
    steps = {"R": straight, "B": diagonal, "N": jumps}
    steps |= {"Q": straight + diagonal, "K": straight + diagonal}

    def reach(position, at):
        piece = position[at]
        mine = piece.isupper()
        r, f = at
        found = []
        if piece in "Pp":
            way = -1 if mine else 1
            if 0 <= r + way < 8 and (r + way, f) not in position:
                found.append((r + way, f))
                if r == (6 if mine else 1) and (r + 2 * way, f) not in position:
                    found.append((r + 2 * way, f))
            for side in (-1, 1):
                other = position.get((r + way, f + side))
                if other and other.isupper() != mine:
                    found.append((r + way, f + side))
            return found
        for dr, df in steps[piece.upper()]:
            y, x = r + dr, f + df
            while 0 <= y < 8 and 0 <= x < 8:
                other = position.get((y, x))
                if other is None or other.isupper() != mine:
                    found.append((y, x))
                if other or piece in "NnKk":
                    break
                y, x = y + dr, x + df
        return found

    legal = []
    for move in reach(pieces, start):
        after = dict(pieces)
        after[move] = after.pop(start)
        king = next(at for at, p in after.items() if p == ("K" if white else "k"))
        attacked = any(
            king in reach(after, at)
            for at, piece in after.items()
            if piece.isupper() != white
        )
        if not attacked:
            legal.append("abcdefgh"[move[1]] + str(8 - move[0]))
    return sorted(legal)
