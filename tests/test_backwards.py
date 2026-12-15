import inspect
import unittest

import gymnasium as gym

import worlds  # noqa: F401
from worlds.backwards.tasks import EXERCISES

SOLUTION = "def solve(values):\n    return sum(v for v in values if v % 2 == 0)\n"


class BackwardsTest(unittest.TestCase):
    def setUp(self):
        self.env = gym.make("Whim/Backwards-v0").unwrapped

    def play(self, text, **options):
        self.env.reset(seed=7, options=options)
        *_, info = self.env.step(text)
        return info

    def test_reversed_program_passes_and_forward_text_fails_in_reversed_mode(self):
        self.assertTrue(self.play(SOLUTION[::-1], task="even-sum")["success"])
        self.assertEqual(self.play(SOLUTION, task="even-sum")["stage"], "syntax")
        self.assertTrue(self.play(SOLUTION, task="even-sum", mode="forward")["success"])

    def test_reference_answers_pass_every_exercise_backwards(self):
        for name, exercise in EXERCISES.items():
            with self.subTest(name):
                source = "import string\n" + inspect.getsource(exercise.reference)
                source += f"solve = {exercise.reference.__name__}\n"
                info = self.play(source[::-1], task=name)
                self.assertEqual((info["passed"], info["tests"]), (9, 9))
                self.assertTrue(info["success"])

    def test_wrong_slow_and_broken_programs_fail(self):
        wrong = "def solve(values):\n    return 0\n"
        info = self.play(wrong[::-1], task="even-sum")
        self.assertFalse(info["success"])
        self.assertEqual(info["stage"], "ran")
        self.assertLess(info["passed"], info["tests"])
        loop = "def solve(values):\n    while True: pass\n"
        self.assertFalse(self.play(loop[::-1], task="even-sum")["success"])
        self.assertEqual(self.play("x = 1"[::-1], task="even-sum")["stage"], "load")

    def test_tuples_printing_and_constant_answers_do_not_slip_through(self):
        rows = "def solve(rows):\n    return list(zip(*rows))\n"
        self.assertFalse(self.play(rows[::-1], task="transpose")["success"])
        chatty = "def solve(values):\n    print('x', end='')\n    return sum(v for v in values if v % 2 == 0)\n"
        self.assertTrue(self.play(chatty[::-1], task="even-sum")["success"])
        yes = "def solve(text):\n    return True\n"
        for seed in range(5):
            self.env.reset(seed=seed, options={"task": "palindrome"})
            *_, info = self.env.step(yes[::-1])
            self.assertFalse(info["success"])

    def test_same_seed_gives_the_same_hidden_inputs(self):
        self.env.reset(seed=11, options={"task": "caesar"})
        first = self.env.inputs
        self.env.reset(seed=11, options={"task": "caesar"})
        self.assertEqual(first, self.env.inputs)
        with self.assertRaises(ValueError):
            self.env.reset(options={"task": "missing"})


if __name__ == "__main__":
    unittest.main()
