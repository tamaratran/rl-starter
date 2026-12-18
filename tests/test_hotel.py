import asyncio

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

pytest.importorskip("PIL")

from worlds.hotel import HotelCheckout

GIFTS = {"Wrapped soap", "Hotel postcard", "Paper slippers", "Espresso pods"}
PANTRY = {"Spring water", "Salted almonds", "Artisan chocolate", "Linen tote bag"}


def test_item_card_hides_category_swatch():
    env = HotelCheckout()
    frame, _ = env.reset(seed=7, options={"rate": "standard"})
    from worlds.hotel.scene import TAG_COLORS

    # The old giveaway badge occupied (22, 311, 175, 340); it must not carry tag colors.
    swatch = tuple(frame[325, 27])
    assert swatch not in TAG_COLORS.values()


def test_seed_and_gym_contract():
    env = gym.make("Whim/HotelCheckout-v0")
    check_env(env.unwrapped, skip_render_check=True)
    first, _ = env.reset(seed=200000)
    np.testing.assert_array_equal(env.reset(seed=200000)[0], first)


@pytest.mark.parametrize(
    "rate,allowed", [("standard", GIFTS), ("pantry-included", GIFTS | PANTRY)]
)
def test_departure_card_changes_pantry_entitlement(rate, allowed):
    env = HotelCheckout()
    with pytest.raises(RuntimeError):
        env.step(0)
    env.reset(seed=19, options={"rate": rate})
    order = env.order
    for i, item in enumerate(order, 1):
        _, reward, done, timeout, info = env.step(int(item in allowed))
        assert reward == 1 and not timeout and done == (i == len(order))
    assert set(info["packed"]) == allowed and info["score"] == 1
    with pytest.raises(RuntimeError):
        env.step(1)


def test_omitted_gift_and_extra_property_fail_on_replay():
    pytest.importorskip("shapely")
    from worlds.headless import collect, replay

    trace = collect("hotel", 42)
    trace["verdict"] = replay(trace)
    assert trace["verdict"]["score"] == 1
    env = HotelCheckout()
    env.reset(seed=42)
    trace["actions"][env.order.index("Bath towel")] = 1
    trace["actions"][env.order.index("Hotel postcard")] = 0
    grade = replay(trace)
    assert grade["score"] == 0
    assert grade["info"]["extra"] == ["Bath towel"]
    assert grade["info"]["missed"] == ["Hotel postcard"]


def test_mcp_uses_same_images_and_terminal_result():
    pytest.importorskip("mcp")
    from truckpark.tool import image_url
    from worlds.hotel import ACTIONS
    from worlds.hotel.mcp import create_server
    from worlds.hotel.train import checkpoint, greedy, state

    async def play():
        env = HotelCheckout()
        frame, _ = env.reset(seed=200000)
        rng = np.random.default_rng(7)
        server = create_server(200000)
        reply = await server.call_tool("observe", {})
        while True:
            assert reply[0].data == image_url(frame).split(",", 1)[1]
            assert len(reply) == 1
            action = greedy(checkpoint()[state(frame)], rng)
            frame, _, done, _, info = env.step(action)
            reply = await server.call_tool("decide", {"choice": ACTIONS[action]})
            if done:
                assert info["score"] == 1 and "1/1" in reply[1].text
                assert reply[0].data == image_url(frame).split(",", 1)[1]
                break

    asyncio.run(play())
