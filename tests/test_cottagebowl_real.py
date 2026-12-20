import itertools
import os

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.cottagebowl import real
from worlds.cottagebowl.real import CHANCE, HEIGHT, VARIANTS, WIDTH, CottageBowlReal


def flat_stills(clip):
    """Stand-in pictures, one flat shade per still, so no test fetches a video."""
    names = list(real.times(clip))
    return {
        name: np.full((HEIGHT, WIDTH, 3), 7 * n + 5, np.uint8)
        for n, name in enumerate(names)
    }


@pytest.fixture(autouse=True)
def drawn_stills(monkeypatch, request):
    if request.node.name != "test_the_fetched_stills_match_their_recorded_marks":
        monkeypatch.setattr(real, "stills", flat_stills)


def right(env):
    """An order that keeps every fixed pair, found by trying them all."""
    for order in itertools.permutations(range(env.count)):
        if all(order.index(a) < order.index(b) for a, b in env.fixed):
            return list(order)


def test_a_seed_shows_the_same_stills_and_nothing_about_the_answer():
    first = gym.make("Whim/CottageBowlReal-v0").unwrapped
    second = CottageBowlReal()
    pictures, info = first.reset(seed=4)
    again, same = second.reset(seed=4)
    assert np.array_equal(pictures, again) and first.shown == second.shown
    assert pictures.shape == (6, HEIGHT, WIDTH, 3) and pictures.dtype == np.uint8
    assert first.observation_space.contains(pictures)
    assert info == same and set(info) == {"statement", "stills"}
    shown = set()
    for seed in range(12):
        env = CottageBowlReal()
        env.reset(seed=seed)
        shown.add((env.clip, tuple(env.shown)))
    assert len(shown) == 12 and len({clip for clip, _ in shown}) == len(real.library())


def test_every_clip_has_an_order_that_cannot_loop_and_names_real_stills():
    for clip, spec in real.library().items():
        names = set(spec["stills"])
        assert spec["url"].startswith("https://www.tiktok.com/@") and len(names) >= 8
        assert set(spec["marks"]) == set(real.times(clip))
        assert all(0 < at < spec["seconds"] for at in spec["stills"].values())
        pairs = real.earlier(clip)
        assert {name for pair in pairs for name in pair} == names
        assert not any((later, first) in pairs for first, later in pairs)


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_right_order_wins_and_guessing_rarely_does(variant):
    count = VARIANTS[variant]["stills"]
    orders = list(itertools.permutations(range(count)))
    for seed in range(6):
        env = CottageBowlReal(**VARIANTS[variant])
        env.reset(seed=seed)
        winning = [
            order
            for order in orders
            if all(order.index(a) < order.index(b) for a, b in env.fixed)
        ]
        assert 1 <= len(winning) <= len(orders) * CHANCE
        assert len(winning) == 1 or "finer" not in variant
        *_, reward, ended, _, verdict = env.step(list(winning[0]))
        assert reward == 1.0 and ended and verdict["success"] and verdict["share"] == 1


def test_a_wrong_order_loses_with_the_share_of_pairs_kept():
    env = CottageBowlReal(stills=4)
    env.reset(seed=2)
    order = right(env)
    assert len(env.fixed) == 6  # four stills are drawn only when their order is total
    swapped = [order[1], order[0], *order[2:]]
    *_, reward, ended, _, verdict = env.step(np.array(swapped))
    assert reward == 0.0 and ended and not verdict["success"]
    assert verdict["share"] == pytest.approx(5 / 6) and verdict["picked"] == swapped
    assert real.replay(2, swapped, stills=4) == verdict
    with pytest.raises(RuntimeError):
        env.step(order)


def test_answers_that_are_not_an_order_are_refused():
    env = CottageBowlReal(stills=4)
    env.reset(seed=0)
    for bad in (
        [0, 1, 2],
        [0, 1, 2, 4],
        [0.0, 1, 2, 3],
        np.array([[0], [1], [2], [3]]),
        [np.True_, 0, 2, 3],
        np.array([1.0, 0, 2, 3]),
        [True, 0, 2, 3],
        3,
        "0123",
    ):
        with pytest.raises(ValueError):
            env.step(bad)
    assert env.verdict is None
    *_, reward, ended, _, verdict = env.step([0, 1, 2, 2])
    assert (reward, ended, verdict["reason"]) == (0.0, True, "named a still twice")
    for bad in (3, 9, 4.0, True):
        with pytest.raises(ValueError):
            CottageBowlReal(stills=bad)


def test_finer_rounds_show_one_unbroken_take_in_its_only_order():
    takes = set()
    for seed in range(40):
        env = gym.make("Whim/CottageBowlReal-v0", stills=6, finer=True).unwrapped
        _, info = env.reset(seed=seed)
        assert info == {"statement": real.FINER, "stills": 6}
        take = {name.split(".")[0] for name in env.shown}
        assert len(take) == 1 and len(set(env.shown)) == 6
        takes |= {(env.clip, *take)}
        moments = real.library()[env.clip]["takes"][take.pop()]
        at = [moments[int(name.split(".")[1])] for name in env.shown]
        order = [int(n) for n in np.argsort(at)]
        assert right(env) == order and len(env.fixed) == 15
        assert env.step(order)[1] == 1.0
        swapped = [order[1], order[0], *order[2:]]
        assert real.replay(seed, swapped, stills=6, finer=True)["success"] is False
    assert len(takes) == sum(len(c["takes"]) for c in real.library().values()) == 6
    for spec in real.library().values():
        for moments in spec["takes"].values():
            assert moments == sorted(set(moments)) and len(moments) == 8
            assert 0 < moments[0] and moments[-1] < spec["seconds"]


def test_a_changed_video_is_refused(monkeypatch, tmp_path):
    monkeypatch.undo()
    monkeypatch.setenv("WHIM_CLIPS", str(tmp_path))
    monkeypatch.setattr(real, "fetch", lambda clip, folder: "video")
    monkeypatch.setattr(
        real, "cut", lambda video, at, crop: np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    )
    real.stills.cache_clear()
    with pytest.raises(RuntimeError, match="has changed"):
        real.stills("noa")
    assert not list(tmp_path.rglob("*.npz"))
    real.stills.cache_clear()


@pytest.mark.skipif(
    not os.environ.get("WHIM_FOOTAGE"), reason="fetches video from TikTok"
)
def test_the_fetched_stills_match_their_recorded_marks():
    real.stills.cache_clear()
    for clip, spec in real.library().items():
        for name, still in real.stills(clip).items():
            assert real.apart(real.mark(still), spec["marks"][name]) <= 12


def test_the_benchmark_shows_the_stills_and_reads_one_order(monkeypatch):
    env = CottageBowlReal(stills=4)
    env.reset(seed=2)
    answer = [n + 1 for n in right(env)]
    asked = []

    def ask(name, prompt, images, schema, cache, budget=16384):
        asked.append((prompt, images))
        return {"proposal": {"order": answer}}

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, saved = extra.cottagebowl_real("x:y", None, "4-stills", 2)
    assert (score, reason, saved) == (1.0, "kept the cooking order", {"picked": answer})
    prompt, images = asked[0]
    assert len(images) == 4 and "numbered 1 to 4" in prompt
    assert not any(name in prompt for name in env.shown) and env.clip not in prompt
    for bad in (answer[:3], [0, 1, 2, 3], [1, 1, 2, 3], [1.0, 2, 3, 4], "1234", None):
        monkeypatch.setattr(
            extra, "ask", lambda *a, bad=bad, **k: {"proposal": {"order": bad}}
        )
        assert extra.cottagebowl_real("x:y", None, "4-stills", 2)[:2] == (
            0.0,
            "gave no order",
        )
    wrong = answer[::-1]
    monkeypatch.setattr(extra, "ask", lambda *a, **k: {"proposal": {"order": wrong}})
    assert extra.cottagebowl_real("x:y", None, "4-stills", 2)[0] == 0.0
    jobs = [job for job in extra.jobs(None) if job[0] == "cottagebowl_real"]
    assert len({job[2] for job in jobs}) == len(jobs) == 30
    for variant in VARIANTS:
        clips = []
        for _, tier, seed, _ in jobs:
            if tier == variant:
                env = CottageBowlReal(**VARIANTS[variant])
                env.reset(seed=seed)
                clips.append(env.clip)
        assert sorted(clips) == sorted(2 * list(real.library()))
