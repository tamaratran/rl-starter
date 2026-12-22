"""Write Python code in reverse: a long function, last character first."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from worlds.fonts import sans

from .judge import kind, run
from .tasks import EXERCISES

MODES = ("reversed", "forward")
TESTS = 8
WIDTH, HEIGHT = 960, 600
LIMIT = 12000
RULES = {
    "reversed": "Submit the whole program reversed character by character: its last character first and its first character last. The grader reverses your submission once and runs the result.",
    "forward": "Submit the program as ordinary Python source.",
}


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


class Backwards(gym.Env):
    """One submission per episode, graded by running hidden inputs through the submitted function."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.action_space = spaces.Text(min_length=0, max_length=LIMIT, charset=CHARSET)
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.task, self.mode = (
            options.get("task", "stack-machine"),
            options.get("mode", "reversed"),
        )
        if self.task not in EXERCISES or self.mode not in MODES:
            raise ValueError("Unknown exercise or submission mode")
        self.exercise = EXERCISES[self.task]
        inputs = [self.exercise.inputs(self.np_random) for _ in range(TESTS)]
        self.inputs = [self.exercise.example, *inputs]
        self.verdict = None
        return self.render(), {"statement": self.statement()}

    def statement(self):
        exercise = self.exercise
        call = ", ".join(repr(arg) for arg in exercise.example)
        return (
            f"Write a Python function named solve. {exercise.statement} "
            f"Example: solve({call}) returns {exercise.reference(*exercise.example)!r}. "
            f"Use only the standard library. {RULES[self.mode]}"
        )

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("The program has already been submitted")
        if not isinstance(action, str) or len(action) > LIMIT:
            raise ValueError(
                f"Submit the program as text of at most {LIMIT} characters"
            )
        source = action[::-1] if self.mode == "reversed" else action
        result = run(source, self.inputs)
        expected = [self.exercise.reference(*args) for args in self.inputs]
        answers = result.get("answers", [])
        passed = sum(
            answer.get("value") == want and answer.get("kind") == kind(want)
            for answer, want in zip(answers, expected)
        )
        success = result["stage"] == "ran" and passed == len(expected)
        reasons = {
            "syntax": "not valid Python once reversed"
            if self.mode == "reversed"
            else "not valid Python",
            "load": "no solve function could be loaded",
            "timeout": "ran out of time",
            "crash": "the program crashed",
            "ran": "all hidden inputs correct" if success else "wrong answers",
        }
        self.verdict = {
            "stage": result["stage"],
            "passed": passed,
            "tests": len(expected),
            "success": success,
            "reason": reasons[result["stage"]],
        }
        return self.render(), float(success), True, False, dict(self.verdict)

    def render(self):
        image = Image.new("RGB", (WIDTH, HEIGHT), "#f4f1ea")
        draw = ImageDraw.Draw(image)
        ink = "#1f2a44"
        draw.rectangle((0, 0, WIDTH, 75), fill=ink)
        draw.text((25, 14), "Backwards", font=sans(34, True), fill="white")
        draw.text(
            (660, 26), f"{self.task} · {self.mode}", font=sans(20), fill="#c9d3ee"
        )
        y = 90
        for line in wrap(draw, self.statement(), sans(15), WIDTH - 50):
            draw.text((25, y), line, font=sans(15), fill=ink)
            y += 21
        if self.verdict:
            good = self.verdict["success"]
            text = f"{self.verdict['passed']} of {self.verdict['tests']} inputs correct · {self.verdict['reason']}"
            draw.text(
                (25, HEIGHT - 50),
                text,
                font=sans(22, True),
                fill="#1f7a4d" if good else "#b3402a",
            )
        return np.asarray(image)


CHARSET = "".join(chr(c) for c in range(32, 127)) + "\n\t"
