"""Store: a web shop seen as screenshots, graded by the simulator alone."""

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.store import (
    LIMIT,
    MOVES,
    PER_PAGE,
    REVIEWS,
    STARS,
    Store,
    delivery,
    replay,
    solve,
)
from worlds.store.film import film

ITEM = {"standard": (4.99, 5), "express": (9.99, 2), "free_over": 25.0}


def click(env, *moves):
    for move in moves:
        out = env.step(MOVES.index(move))
    return out


def find(env, test, option=1):
    """Open the first listing that passes the test and put that size in the cart."""
    index = next(i for i, item in enumerate(env.listings) if test(item))
    place = env.order.index(index)
    turns = ["next page"] * (place // PER_PAGE)
    click(
        env, *turns, f"open {place % PER_PAGE + 1}", f"option {option}", "add to cart"
    )
    return env.listings[index]


def test_delivery_is_free_only_for_standard_over_the_threshold():
    assert delivery(ITEM, "standard", 29.99) == (0.0, 5)
    assert delivery(ITEM, "express", 29.99) == (9.99, 2)
    assert delivery(ITEM, "standard", 24.99) == (4.99, 5)
    assert delivery(ITEM | {"free_over": 0.0}, "standard", 29.99) == (4.99, 5)


@pytest.mark.parametrize("seed", range(25))
def test_every_visit_has_one_answer_and_traps(seed):
    env = Store()
    env.reset(seed=seed)
    assert len(env.listings) == 24 and sum(i["sponsored"] for i in env.listings) == 2
    assert all(i["sponsored"] for i in env.listings[:2])
    for item in env.listings:
        sizes, prices = zip(*item["options"])
        assert list(sizes) == sorted(set(sizes)) and list(prices) == sorted(set(prices))
    totals = sorted(t for t in map(env.best, env.listings) if t is not None)
    assert len(totals) >= 4 and totals[1] - totals[0] >= 1
    answer = env.answer()
    assert not answer["sponsored"] and answer["stock"]
    assert answer["stars"] >= STARS and answer["reviews"] >= REVIEWS
    start = answer["options"][0][1]
    assert sum(i["stock"] and i["options"][0][1] < start for i in env.listings) >= 5


@pytest.mark.parametrize("seed", range(10))
def test_reference_shopper_wins_and_replays(seed):
    env = Store()
    env.reset(seed=seed)
    actions = solve(env)
    frame, info = replay(seed, actions)
    assert info["success"] and info["reason"] == "best order"
    again, same = replay(seed, [MOVES[a] for a in actions])
    assert same == info and np.array_equal(frame, again)
    assert frame.shape == (768, 1024, 3)


def test_wrong_orders_get_their_reason():
    env = Store()
    env.reset(seed=0)
    find(env, lambda i: i["stock"] and i["reviews"] < REVIEWS)
    assert click(env, "cart", "place order")[4]["reason"] == "not what was asked for"

    env.reset(seed=0)
    small = lambda i: i["stock"] and i["options"][0][0] < env.size
    find(env, small, option=1)
    assert click(env, "cart", "place order")[4]["reason"] == "not what was asked for"

    env.reset(seed=0)
    find(env, lambda i: env.fits(i, 2) and i["standard"][1] > env.days, option=3)
    *_, info = click(env, "cart", "standard delivery", "place order")
    assert info["reason"] == "arrives late"

    env.reset(seed=0)
    answer = env.answer()
    total, option, speed = min(env.ways(answer))
    find(env, lambda i: i is answer, option=option + 1)
    other = "express" if speed == "standard" else "standard"
    click(env, "cart", f"{other} delivery")
    assert env.bill()[2] != total
    *_, done, _, info = click(env, "place order")
    assert done and info["reason"] in ("costs more than needed", "arrives late")

    env.reset(seed=0)
    find(env, lambda i: i is env.answer())
    click(env, "add to cart")
    assert (
        click(env, "cart", "place order")[4]["reason"] == "ordered more than one item"
    )


def test_pages_sort_cart_and_clicks_the_page_does_not_offer():
    env = Store()
    first, _ = env.reset(seed=1)
    assert env.screen == "results" and len(env.shown()) == PER_PAGE
    same, *_ = click(env, "add to cart", "place order", "remove 1", "previous page")
    assert np.array_equal(first, same) and env.clicks == 4
    turned, *_ = click(env, "next page")
    assert env.page == 1 and not np.array_equal(first, turned)
    click(env, "next page", "next page", "next page")
    assert env.page == 3
    click(env, "sort by price")
    prices = [env.listings[i]["options"][0][1] for i in env.order[2:]]
    assert env.page == 0 and prices == sorted(prices)
    assert all(env.listings[i]["sponsored"] for i in env.order[:2])
    click(env, "open 3")
    assert env.screen == "product" and env.viewing == env.order[2]
    click(env, "option 3")
    assert env.option == 2
    sold_out = next(i for i, item in enumerate(env.listings) if not item["stock"])
    env.viewing = sold_out
    click(env, "add to cart")
    assert env.cart == []
    click(env, "cart", "place order")
    assert env.screen == "cart" and env.reason == "shopping"
    click(env, "back")
    assert env.screen == "results"


def test_removing_and_delivery_change_the_bill():
    env = Store()
    env.reset(seed=2)
    item = find(env, lambda i: i["stock"], option=2)
    price = item["options"][1][1]
    click(env, "cart")
    assert env.cart[0][1] == 1
    assert env.bill()[:2] == (price, delivery(item, "standard", price)[0])
    click(env, "express delivery")
    cost, days = item["express"]
    assert env.bill()[1:] == (cost, round(price + cost, 2), days)
    click(env, "remove 1")
    assert env.cart == [] and env.bill() == (0, 0, 0, 0)


def test_the_visit_times_out_without_an_order():
    env = Store()
    env.reset(seed=0)
    for _ in range(LIMIT - 1):
        *_, done, _, info = click(env, "next page")
        assert not done
    *_, reward, done, _, info = click(env, "next page")
    assert done and reward == 0 and info["reason"] == "no order placed"
    with pytest.raises(RuntimeError):
        env.step(0)


def test_gym_make_and_bad_action():
    env = gym.make("Whim/Store-v0")
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.unwrapped.step(len(MOVES))


def test_model_sees_only_the_page_and_its_own_notes(monkeypatch):
    env = Store()
    env.reset(seed=1)
    script = iter([MOVES[a] for a in solve(env)])
    prompts = []

    def ask(model, prompt, image, schema, cache, **_):
        prompts.append(prompt)
        assert image.size == (1024, 768)
        assert schema["properties"]["click"]["enum"] == list(MOVES)
        return {
            "proposal": {"click": next(script), "notes": f"note {len(prompts)}"},
            "request_hash": "h",
            "input_tokens": 1,
            "output_tokens": 1,
            "cost": 0.0,
            "seconds": 0.0,
        }

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, more = extra.store("m", None, 1)
    assert (score, reason) == (1.0, "best order") and more["actions"][
        -1
    ] == "place order"
    assert '"note 1"' in prompts[1] and env.brief() in prompts[0]
    hidden = [i["brand"] for i in env.listings] + ["$", "ratings", "arrives in"]
    assert not any(word in p for p in prompts for word in hidden)

    monkeypatch.setattr(
        extra,
        "ask",
        lambda *a, **k: {**ask(*a, **k), "proposal": {"click": "buy", "notes": ""}},
    )
    script = iter(["cart"])
    score, reason, _, more = extra.store("m", None, 1)
    assert (score, reason, more["actions"]) == (0.0, "sent no click", [])


def test_film_refuses_a_score_that_does_not_replay(tmp_path):
    env = Store()
    env.reset(seed=0)
    actions = [MOVES[a] for a in solve(env)]
    row = {"seed": 0, "actions": actions, "score": 0.0, "reason": "arrives late"}
    with pytest.raises(ValueError):
        film(row, "m", tmp_path / "a.mp4")
    assert not (tmp_path / "a.mp4").exists()
    path = film(row | {"score": 1.0, "reason": "best order"}, "m", tmp_path / "a.mp4")
    assert path.stat().st_size > 1000
    none = {"seed": 0, "actions": [], "score": 0.0, "reason": "sent no click"}
    assert film(none, "m", tmp_path / "b.mp4").exists()
