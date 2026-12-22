import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.geoguesser import HERE, ROOMS, Geoguesser, book, km, replay, spell


def test_every_photo_is_on_disk_and_its_country_is_listed():
    photos, countries = book()["photos"], book()["countries"]
    assert len(photos) == 108 and len(countries) == 51
    assert len({photo["id"] for photo in photos}) == 108
    for photo in photos:
        assert photo["room"] in ROOMS and photo["country"] in countries
        assert (HERE / "photos" / f"{photo['id']}.jpg").exists()
    assert len(list((HERE / "photos").glob("*.jpg"))) == 108


@pytest.mark.parametrize("room", ROOMS)
def test_seeds_0_to_35_show_each_home_once(room):
    env = gym.make("Whim/Geoguesser-v0", room=room).unwrapped
    first, info = env.reset(seed=0)
    again, _ = env.reset(seed=0)
    assert env.observation_space.contains(first) and (first == again).all()
    assert len(info["countries"]) == 51 and "country" not in info
    seen = set()
    for seed in range(36):
        env.reset(seed=seed)
        seen.add(env.photo["id"])
    assert len(seen) == 36
    assert len({env.photos[i]["country"] for i in env.order[:6]}) >= 5


def test_only_the_right_country_wins_and_a_miss_says_how_far():
    env = Geoguesser()
    env.reset(seed=0)
    right = env.photo["country"]
    wrong = next(c for c in env.countries if c != right)
    reward, info = replay(0, "living room", right.upper())
    assert reward == 1.0 and info["reason"] == "right country" and info["km"] == 0
    reward, info = replay(0, "living room", wrong)
    assert reward == 0.0 and info["reason"] == f"{km(wrong, right)} km away"
    assert info["country"] == right and info["km"] > 0
    for junk in ("Atlantis", "", None, 7):
        assert replay(0, "living room", junk)[1]["reason"] == "not a listed country"
    env.step(0)
    with pytest.raises(RuntimeError):
        env.step(0)
    env.reset(seed=0)
    with pytest.raises(ValueError, match="listed country"):
        env.step(52)
    with pytest.raises(ValueError, match="room must be"):
        Geoguesser(room="garage")


def test_distances_and_spellings():
    assert 700 < km("France", "Spain") < 900 and km("India", "India") == 0
    assert 14000 < km("India", "Brazil") < 16000
    assert spell("cote d ivoire") == "Cote d'Ivoire" and spell(" south korea ")
    assert spell("USA") is None


def test_model_guesses_are_graded_by_the_environment(monkeypatch, tmp_path):
    env = Geoguesser(room="kitchen")
    env.reset(seed=2)
    right = env.photo["country"]
    wrong = next(c for c in env.countries if c != right)
    replies = iter([right, right.lower(), wrong, "Narnia", None])
    seen = []

    def ask(model, prompt, image, schema, cache):
        seen.append((prompt, image.size, schema))
        return {"proposal": {"country": next(replies)}}

    monkeypatch.setattr(extra, "ask", ask)
    results = [extra.geoguesser("m", tmp_path, "kitchen", 2)[:2] for _ in range(5)]
    assert results == [
        (1.0, "right country"),
        (1.0, "right country"),
        (0.0, f"{km(wrong, right)} km away"),
        (0.0, "not a listed country"),
        (0.0, "not a listed country"),
    ]
    prompt, size, schema = seen[0]
    assert size == (1024, 768) and schema["required"] == ["country"]
    assert "It shows the kitchen" in prompt and "Bangladesh, Bolivia" in prompt
    kinds = [kind for name, kind, *_ in extra.jobs(None) if name == "geoguesser"]
    assert len(kinds) == 18 and set(kinds) == set(ROOMS)
