import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.weigh import HERE, Weigh, book, grade, replay


def test_every_plate_is_on_disk_and_its_food_adds_up():
    plates = book()["plates"]
    assert len(plates) == 36 and len({plate["id"] for plate in plates}) == 36
    for plate in plates:
        assert 30 <= plate["grams"] <= 900
        assert abs(sum(grams for _, grams in plate["food"]) - plate["grams"]) <= 3
        assert (HERE / "photos" / f"{plate['id']}.jpg").exists()
    assert len(list((HERE / "photos").glob("*.jpg"))) == 36


def test_no_single_guess_wins_many_plates():
    env = Weigh()
    weights = [env.plates[i]["grams"] for i in env.order]
    for shown, most in ((weights[:18], 3), (weights, 6)):
        best = max(sum(grade(guess, w)[0] for w in shown) for guess in range(1, 1000))
        assert best <= most


def test_seeds_0_to_35_show_each_plate_once_and_hide_the_weight():
    env = gym.make("Whim/Weigh-v0").unwrapped
    first, info = env.reset(seed=0)
    again, _ = env.reset(seed=0)
    assert env.observation_space.contains(first) and (first == again).all()
    assert set(info) == {"success", "reason"}
    seen = set()
    for seed in range(36):
        env.reset(seed=seed)
        seen.add(env.plate["id"])
    assert len(seen) == 36


def test_a_guess_within_a_fifth_wins():
    assert grade(80, 100)[0] == 1.0 and grade(120, 100)[0] == 1.0
    assert grade(79.9, 100)[0] == 0.0 and grade(120.1, 100)[0] == 0.0
    assert grade(150, 100)[1]["reason"] == "too heavy: 150 g against 100 g, 50% off"
    assert grade(50, 100)[1]["reason"] == "too light: 50 g against 100 g, 50% off"


def test_one_step_ends_the_round_and_bad_weights_are_refused():
    env = Weigh()
    env.reset(seed=3)
    with pytest.raises(ValueError):
        env.step(0)
    with pytest.raises(ValueError):
        env.step(float("nan"))
    _, reward, done, _, info = env.step(env.plate["grams"])
    assert reward == 1.0 and done and info["photo"] == env.plate["id"]
    with pytest.raises(RuntimeError):
        env.step(100)
    assert replay(3, info["grams"])[0] == 1.0
    assert replay(3, info["grams"] * 2)[0] == 0.0
    assert replay(3, "heavy")[1]["reason"] == "not a weight from 1 to 5000 grams"


def test_model_guesses_are_graded_by_the_environment(monkeypatch, tmp_path):
    env = Weigh()
    env.reset(seed=2)
    grams = env.plate["grams"]
    replies = iter([grams * 1.1, grams * 3, "lots", None, -5])
    seen = []

    def ask(model, prompt, image, schema, cache):
        seen.append((prompt, image.size, schema))
        return {"proposal": {"grams": next(replies)}}

    monkeypatch.setattr(extra, "ask", ask)
    results = [extra.weigh("m", tmp_path, 2)[:2] for _ in range(5)]
    assert [reward for reward, _ in results] == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert results[0][1].startswith("right weight") and results[1][1].startswith(
        "too heavy"
    )
    assert {reason for _, reason in results[2:]} == {
        "not a weight from 1 to 5000 grams"
    }
    prompt, size, schema = seen[0]
    assert size == (640, 480) and schema["required"] == ["grams"]
    assert not any(name in prompt for name, _ in env.plate["food"])
    assert len([1 for name, *_ in extra.jobs(None) if name == "weigh"]) == 18
