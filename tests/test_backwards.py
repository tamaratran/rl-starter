import inspect
import unittest

import gymnasium as gym

import worlds  # noqa: F401
from worlds.backwards import LIMIT
from worlds.backwards.tasks import EXERCISES


def source(name):
    reference = EXERCISES[name].reference
    return inspect.getsource(reference) + f"solve = {reference.__name__}\n"


SOLUTION = source("number-words")


class BackwardsTest(unittest.TestCase):
    def setUp(self):
        self.env = gym.make("Whim/Backwards-v0").unwrapped

    def play(self, text, **options):
        self.env.reset(seed=7, options=options)
        *_, info = self.env.step(text)
        return info

    def test_reversed_program_passes_and_forward_text_fails_in_reversed_mode(self):
        self.assertTrue(self.play(SOLUTION[::-1], task="number-words")["success"])
        self.assertEqual(self.play(SOLUTION, task="number-words")["stage"], "syntax")
        self.assertTrue(
            self.play(SOLUTION, task="number-words", mode="forward")["success"]
        )

    def test_reference_answers_pass_every_exercise_backwards(self):
        for name in EXERCISES:
            with self.subTest(name):
                info = self.play(source(name)[::-1], task=name)
                self.assertEqual((info["passed"], info["tests"]), (9, 9))
                self.assertTrue(info["success"])

    def test_every_exercise_takes_a_long_program_and_fits_the_picture(self):
        for name in EXERCISES:
            with self.subTest(name):
                lines = source(name).count("\n")
                self.assertTrue(40 <= lines <= 100, lines)
                self.assertLessEqual(len(source(name)), LIMIT)
                image, _ = self.env.reset(options={"task": name})
                blank = image[-70:-55]  # the statement stops above the verdict line
                self.assertTrue((blank == blank[0, 0]).all())

    def test_wrong_slow_and_broken_programs_fail(self):
        wrong = "def solve(value):\n    return 0\n"
        info = self.play(wrong[::-1], task="number-words")
        self.assertFalse(info["success"])
        self.assertEqual(info["stage"], "ran")
        self.assertLess(info["passed"], info["tests"])
        loop = "def solve(value):\n    while True: pass\n"
        self.assertFalse(self.play(loop[::-1], task="number-words")["success"])
        self.assertEqual(self.play("x = 1"[::-1], task="number-words")["stage"], "load")

    def test_tuples_printing_and_constant_answers_do_not_slip_through(self):
        rows = source("chess-moves").replace(
            "return sorted(legal)", "return tuple(sorted(legal))"
        )
        self.assertFalse(self.play(rows[::-1], task="chess-moves")["success"])
        chatty = source("chess-moves").replace(
            "    legal = []", "    print('x', end='')\n    legal = []"
        )
        self.assertTrue(self.play(chatty[::-1], task="chess-moves")["success"])
        for task, answer in (
            ("calculator", "'error'"),
            ("query", "[]"),
            ("chess-moves", "[]"),
        ):
            constant = f"def solve(*args):\n    return {answer}\n"
            for seed in range(5):
                self.env.reset(seed=seed, options={"task": task})
                *_, info = self.env.step(constant[::-1])
                self.assertFalse(info["success"])

    def test_same_seed_gives_the_same_hidden_inputs(self):
        self.env.reset(seed=11, options={"task": "warehouse"})
        first = self.env.inputs
        self.env.reset(seed=11, options={"task": "warehouse"})
        self.assertEqual(first, self.env.inputs)
        with self.assertRaises(ValueError):
            self.env.reset(options={"task": "missing"})


if __name__ == "__main__":
    unittest.main()
