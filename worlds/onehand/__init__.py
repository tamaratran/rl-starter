"""One Hand: write Python using only the keys on one half of the keyboard."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from worlds.fonts import sans

from .tasks import LEFT_TASKS, TASKS

ROWS = ("`1234567890-=", "qwertyuiop[]\\", "asdfghjkl;'", "zxcvbnm,./")
SPLIT = (6, 5, 5, 5)  # keys the left hand types in each row
SHIFT = dict(zip("`1234567890-=[]\\;',./", '~!@#$%^&*()_+{}|:"<>?'))
RIGHT = "".join(row[n:] for row, n in zip(ROWS, SPLIT))
LEFT = "".join(c for row, n in zip(ROWS, SPLIT) for c in row[:n] if c.isalnum())
LEFT_LETTERS = "".join(c for c in LEFT if c.isalpha())
SIGNS = "".join(c for c in (*SHIFT, *SHIFT.values()) if not c.isalnum())
ALLOWED = {
    # every key of the right half, with or without shift
    "right": frozenset(
        RIGHT + RIGHT.upper() + "".join(SHIFT[c] for c in RIGHT if c in SHIFT) + " \n"
    ),
    # letters of the left half and no digits; punctuation is free, as the left half has
    # no brackets, colon, equals sign or quotes
    "left": frozenset(LEFT_LETTERS + LEFT_LETTERS.upper() + SIGNS + " \n\t"),
}
TESTS = 8
LIMIT = 20000
WIDTH, HEIGHT = 960, 600
KEYS = {
    "right": (
        "Write a Python program using only the keys on the right half of a QWERTY "
        "keyboard: the letters y u i o p h j k l n m, the digits 6 7 8 9 0, and the "
        "punctuation - = [ ] \\ ; ' , . / with or without shift (so also ^ & * ( ) _ + "
        '{ } | : " < > ? and those letters in capitals), plus space and Enter. Any '
        "other character, including Tab, fails the program."
    ),
    "left": (
        "Write a Python program whose letters all come from the left half of a QWERTY "
        "keyboard: the letters q w e r t a s d f g z x c v b, in either case. It may "
        "hold no digits at all, not even inside a string. Punctuation, spaces, Tab and "
        "Enter are free. Any other letter, or any digit, fails the program. Only names "
        "you can type exist: "
        "the built-ins are abs, set, str and reversed and nothing else, so there is no "
        "exec, vars or getattr."
    ),
}
# The only built-ins a left-hand program is given: the harmless ones that hand can spell.
BUILTINS = {"right": None, "left": ["abs", "set", "str", "reversed"]}
OUT = {"right": "y", "left": "r"}
GAMES = {"right": TASKS, "left": LEFT_TASKS}
RULES = (
    "{keys} {given} The program must leave its answer in a variable named {out}; nothing "
    "it prints is read. It is run once per hidden input and every answer must be "
    "right. At most {limit} characters."
)


def banned(source, hand="right"):
    """The characters of `source` that hand may not type, in order, without repeats."""
    return "".join(dict.fromkeys(c for c in source if c not in ALLOWED[hand]))


def wrap(draw, text, font, width):
    lines, line = [], ""
    for word in text.split():
        trial = (line + " " + word).strip()
        if draw.textlength(trial, font=font) > width and line:
            lines.append(line)
            line = word
        else:
            line = trial
    return [*lines, line]


class OneHand(gym.Env):
    """One program per episode, typed with one hand only, run on hidden inputs.

    `options["task"]` picks one of `TASKS` and `options["hand"]` is `right` or `left`. The inputs arrive as variables and the
    answer is read from `y`; the left hand's input is `x` and its answer `r`, and it is given
    only the built-ins in `BUILTINS`. Running or compiling code from a string raises an error.
    The program fails if it holds a character outside
    `ALLOWED[hand]`, and otherwise wins when `y` is right for the example and for every one
    of the `TESTS` inputs drawn from the seed.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.action_space = spaces.Text(min_length=0, max_length=LIMIT, charset=CHARSET)
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        hand = options.get("hand", "right")
        name = options.get("task", "fibonacci" if hand == "right" else "sudoku")
        if hand not in GAMES or name not in GAMES[hand]:
            raise ValueError(
                f"hand must be right or left; the right hand's tasks are {', '.join(TASKS)} "
                f"and the left hand's {', '.join(LEFT_TASKS)}"
            )
        self.name, self.hand = name, hand
        self.task = GAMES[hand][name]
        drawn = [self.task.inputs(self.np_random) for _ in range(TESTS)]
        self.inputs = [self.task.example, *self.task.edges, *drawn]
        self.verdict = None
        return self.render(), {"statement": self.statement()}

    def statement(self):
        task = self.task
        shown = ", ".join(f"{k} = {v!r}" for k, v in task.example.items())
        out = OUT[self.hand]
        given = f"{task.statement} Example: {shown} gives {out} = {task.answer(**task.example)!r}."
        return RULES.format(keys=KEYS[self.hand], given=given, out=out, limit=LIMIT)

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("The program has already been submitted")
        if not isinstance(action, str) or len(action) > LIMIT:
            raise ValueError(
                f"Submit the program as text of at most {LIMIT} characters"
            )
        tests, wrong = len(self.inputs), banned(action, self.hand)
        if wrong:
            shown = " ".join(repr(c)[1:-1] for c in wrong[:12])
            self.verdict = {
                "stage": "keys",
                "passed": 0,
                "tests": tests,
                "success": False,
                "reason": f"uses keys it may not: {shown}",
            }
            return self.render(), 0.0, True, False, dict(self.verdict)
        from .judge import run  # needs Unix's `resource`; importing the game does not

        result = run(action, self.inputs, OUT[self.hand], BUILTINS[self.hand])
        expected = [self.task.answer(**given) for given in self.inputs]
        answers = result.get("answers", [])
        passed = sum(
            "value" in answer and same(answer["value"], want)
            for answer, want in zip(answers, expected)
        )
        success = result["stage"] == "ran" and passed == tests
        reasons = {
            "syntax": "not valid Python",
            "timeout": "ran out of time",
            "crash": "the program crashed",
            "ran": "all hidden inputs correct" if success else "wrong answers",
        }
        self.verdict = {
            "stage": result["stage"],
            "passed": passed,
            "tests": tests,
            "success": success,
            "reason": reasons[result["stage"]],
        }
        return self.render(), float(success), True, False, dict(self.verdict)

    def render(self):
        image = Image.new("RGB", (WIDTH, HEIGHT), "#f4f1ea")
        draw = ImageDraw.Draw(image)
        ink = "#1f2a44"
        draw.rectangle((0, 0, WIDTH, 75), fill=ink)
        draw.text(
            (25, 14), f"{self.hand.title()} Hand", font=sans(34, True), fill="white"
        )
        draw.text((700, 26), self.name, font=sans(20), fill="#c9d3ee")
        size, top = 58, 100
        for r, row in enumerate(ROWS):
            for c, key in enumerate(row):
                x, y = 60 + r * 28 + c * (size + 6), top + r * (size + 6)
                lit = key in ALLOWED[self.hand] and (
                    self.hand == "right" or key.isalnum()
                )
                draw.rounded_rectangle(
                    (x, y, x + size, y + size),
                    8,
                    fill="#ffffff" if lit else "#d9d4c7",
                    outline=ink if lit else "#bdb7a8",
                    width=2,
                )
                draw.text(
                    (x + size / 2, y + size / 2),
                    key.upper(),
                    font=sans(22, lit),
                    fill=ink if lit else "#a59f90",
                    anchor="mm",
                )
        y = top + 4 * (size + 6) + 14
        given = self.statement().removeprefix(KEYS[self.hand] + " ")
        for line in wrap(draw, given, sans(17), WIDTH - 50)[:7]:
            draw.text((25, y), line, font=sans(17), fill=ink)
            y += 24
        if self.verdict:
            good = self.verdict["success"]
            text = (
                f"{self.verdict['passed']} of {self.verdict['tests']} inputs correct · "
                f"{self.verdict['reason']}"
            )
            draw.text(
                (25, HEIGHT - 44),
                text,
                font=sans(22, True),
                fill="#1f7a4d" if good else "#b3402a",
            )
        return np.asarray(image)


def same(value, want):
    """Whether `y` is the wanted answer. True counts as 1 but 1 does not count as [1]."""
    if isinstance(want, list):
        return isinstance(value, list) and value == want
    if isinstance(want, str):
        return isinstance(value, str) and value == want
    return isinstance(value, (bool, int, float)) and value == want


CHARSET = "".join(chr(c) for c in range(32, 127)) + "\n\t"
