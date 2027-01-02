import json
from itertools import pairwise

from worlds.cameraman.agent import FRAMES, grade, real


def test_the_real_cameras_path_scores_full():
    assert grade(json.dumps({"frames": real()}))["score"] > 0.999


def test_a_camera_that_never_moves_scores_nothing():
    assert grade(json.dumps({"frames": [[90, 0, 0.75]] * FRAMES}))["score"] == 0


def test_a_malformed_answer_scores_nothing():
    for text in ('{"frames": [[1, 0, 1]]}', '{"rows": []}', json.dumps({"frames": [[400, 0, 1]] * FRAMES})):
        assert grade(text)["score"] == 0


def test_the_dancers_stand_in_a_circle_around_the_tripod():
    import numpy as np

    from worlds.cameraman import circle
    from worlds.cameraman.scene import CUTS, FLOOR

    cameras, joints = circle.staged()
    for dancer, (start, end) in enumerate(pairwise(CUTS)):
        hips = joints[start:end, 7:9].mean(axis=1) - circle.EYE
        around = np.degrees(np.arctan2(hips[:, 0], -hips[:, 2])) % 360
        assert np.abs((around - dancer * circle.APART + 180) % 360 - 180).max() < 15
        assert 150 < np.median(np.hypot(hips[:, 0], hips[:, 2])) < 400
        soles = joints[start:end, 11:, 1].min(axis=1)
        assert abs(np.median(soles) + FLOOR) < 25  # ankles just above the carpet
        assert (soles + FLOOR).min() > 0  # and never under it, where the film would hide them
    assert np.abs(np.diff(cameras[:, 0])).max() < 70  # it turns to the next dancer at a cut


def test_turning_away_or_zooming_wrongly_costs():
    import numpy as np

    path = np.array(real())
    assert grade(json.dumps({"frames": (path + [8, 0, 0]).tolist()}))["score"] < 0.3
    assert grade(json.dumps({"frames": (path * [1, 1, 1.2]).tolist()}))["score"] < 0.8
    assert grade(json.dumps({"frames": (path + [180, 0, 0]).clip(-60, 360).tolist()}))["score"] == 0
