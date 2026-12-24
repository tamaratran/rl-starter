import json

from worlds.cameraman.agent import FRAMES, grade, real


def test_the_real_cameras_path_scores_full():
    assert grade(json.dumps({"frames": real()}))["score"] > 0.999


def test_a_camera_that_never_moves_scores_nothing():
    assert grade(json.dumps({"frames": [[2.5, 0, 0.75]] * FRAMES}))["score"] == 0


def test_a_malformed_answer_scores_nothing():
    for text in ('{"frames": [[1, 0, 1]]}', '{"rows": []}', json.dumps({"frames": [[9, 0, 1]] * FRAMES})):
        assert grade(text)["score"] == 0
