import pytest

from worlds.sudoku1000 import Sudoku1000
from worlds.sudoku1000.film import film, pictures


def saved(numbers=None):
    env = Sudoku1000(cells=2, blanks=4)
    env.reset(seed=0)
    return {
        "environment": "sudoku1000",
        "variant": "2 cells, 4 blanks",
        "seed": 0,
        "numbers": numbers or env.answers,
        "score": 1.0,
    }


def test_film_shows_the_round_and_refuses_a_score_that_does_not_regrade(tmp_path):
    shots = list(pictures(saved(), "m"))
    assert len(shots) > 100 and shots[0].size == (960, 600)
    wrong = saved()
    wrong["numbers"] = [n % 1000 + 1 for n in wrong["numbers"]]
    with pytest.raises(ValueError):
        film(wrong, "m", tmp_path / "a.mp4")
