import pytest

from worlds.vinyl import Vinyl
from worlds.vinyl.film import film, pictures


def saved(notes=None, score=1.0):
    env = Vinyl(count=4)
    env.reset(seed=0)
    return {
        "environment": "vinyl",
        "variant": "4 notes, white keys",
        "seed": 0,
        "notes": notes or [env.notes[n] for n in env.tune],
        "score": score,
        "reason": "did not name 4 notes",
    }


def test_film_shows_the_round_and_refuses_a_score_that_does_not_regrade(tmp_path):
    shots = list(pictures(saved(), "m"))
    assert len(shots) > 150 and shots[0].size == (960, 600)
    assert len(list(pictures(saved(["C4"], 0.0), "m"))) < len(shots)
    with pytest.raises(ValueError):
        film(saved(["C3", "D3", "C3", "D3"]), "m", tmp_path / "a.mp4")
