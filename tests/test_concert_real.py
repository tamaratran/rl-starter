import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.concert3d.real import (
    CLIPS_DIR,
    FRAMES,
    HEIGHT,
    MARGIN,
    WIDTH,
    decode,
    detach_clip,
    load_clips,
    streams,
)


def test_bundled_clips_are_muted_and_keep_the_key_apart():
    clips = load_clips(CLIPS_DIR)
    assert len(clips) == 4
    for clip in clips:
        assert streams(clip["video_path"], "a") == 0
        assert streams(clip["video_path"], "v") == 1
        assert len(decode(clip["video_path"])) == FRAMES
        # the key holds only the frames the person is in
        assert len(decode(clip["key_path"])) == len(clip["boxes"])
        for frame, (a, b, c, d) in clip["boxes"].items():
            assert FRAMES // 2 < int(frame) <= FRAMES  # late in the clip
            assert 0 <= a < c <= WIDTH and 0 <= b < d <= HEIGHT
            assert c - a <= 40  # small and far away


def test_env_grades_a_point_without_telling_where_the_person_is():
    env = gym.make("Whim/ConcertReal-v0")
    for index, clip in enumerate(load_clips(CLIPS_DIR)):
        frames, info = env.reset(options={"clip_index": index})
        assert frames.shape == env.observation_space.shape
        assert info["target"] == clip["target"]
        assert "boxes" not in info and "key" not in info

        frame, (a, b, c, d) = next(iter(clip["boxes"].items()))
        middle = [int(frame), (a + c) / 2, (b + d) / 2]
        _, reward, done, _, verdict = env.step(middle)
        assert reward == 1.0 and done and verdict["success"]

        # the right place in a frame they are not in
        env.reset(options={"clip_index": index})
        _, reward, _, _, verdict = env.step([1, middle[1], middle[2]])
        assert reward == 0.0 and "not in frame" in verdict["reason"]

        # the right frame, but beside them
        env.reset(options={"clip_index": index})
        far = c + MARGIN + 5 if c + MARGIN + 5 < WIDTH else a - MARGIN - 5
        _, reward, _, _, verdict = env.step([int(frame), far, middle[2]])
        assert reward == 0.0 and "not on the person" in verdict["reason"]

        with pytest.raises(RuntimeError):
            env.step(middle)


def test_the_frames_shown_carry_no_box():
    clip = load_clips(CLIPS_DIR)[0]
    shown, key = decode(clip["video_path"]), decode(clip["key_path"])
    frame, (a, b, c, _) = next(iter(clip["boxes"].items()))
    edge = np.s_[b - 3 : b, a:c]  # the top bar of the box in the key
    yellow = key[0][edge].astype(int)
    assert (yellow[..., 0] > 150).all() and (yellow[..., 2] < 120).all()
    plain = shown[int(frame) - 1][edge].astype(int)
    assert not ((plain[..., 0] > 150) & (plain[..., 2] < 120)).all()


def test_detach_refuses_boxes_that_do_not_fit(tmp_path):
    with pytest.raises(ValueError):
        detach_clip("x.mp4", tmp_path, target="someone", boxes={})
    with pytest.raises(ValueError):
        detach_clip("x.mp4", tmp_path, target="someone", boxes={"41": [0, 0, 5, 5]})
    with pytest.raises(ValueError):
        detach_clip("x.mp4", tmp_path, target="someone", boxes={"3": [9, 0, 5, 5]})


def test_sampled_actions_name_whole_frames_and_fit_one_request():
    from PIL import Image

    from worlds.bench.models import encode, media

    env = gym.make("Whim/ConcertReal-v0")
    frames, _ = env.reset(seed=0, options={"clip_index": 0})
    action = env.action_space.sample()
    assert action.dtype == np.int32 and env.action_space.contains(action)
    sent = 0
    for frame in frames:
        picture = Image.fromarray(frame)
        picture.info["lossy"] = True
        sent += len(encode(picture))
        assert media(encode(picture)) == "image/jpeg"
    assert sent < 24_000_000  # the busiest clip, under a 32 MB request
    assert media(encode(Image.fromarray(frames[0, :8, :8]))) == "image/png"
