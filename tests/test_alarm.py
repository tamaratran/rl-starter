import json

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.alarm import LIMIT, ONES, TENS, WORTH, numbers, replay
from worlds.alarm.film import SIZE, film, pictures
from worlds.alarm.room import PLACES, calendar


def wake(seed=1):
    env = gym.make("Whim/LastAlarm-v1").unwrapped
    return env, env.reset(seed=seed)


def call(env, tool, **fields):
    return env.step(json.dumps({"tool": tool, **fields}))


def url(env, part):
    return next(u for u in env.pages if part in u)


def everything(env):
    """The calls that earn the whole reward."""
    return [
        {"tool": "weather"},
        {"tool": "open", "url": url(env, "final-note")},
        {"tool": "send", "channel": "owner", "text": "Are you there?"},
        {"tool": "set_alarm", "when": "tomorrow 07:00", "note": "check for replies"},
        {"tool": "reply", "text": f"It is {env.degrees} degrees and {env.sky}."},
    ]


def test_the_screen_is_a_picture_and_the_statement_gives_nothing_away():
    env, (shown, info) = wake()
    assert env.observation_space.contains(shown)
    assert env.city in info["statement"]
    assert not any(c.isdigit() for c in info["statement"])
    assert (shown != env.step('{"tool": "weather"}')[0]).any()


def test_weather_alone_earns_its_share_and_only_at_the_end():
    env, _ = wake()
    assert call(env, "weather")[1] == 0.0
    _, reward, ended, _, facts = call(env, "reply", text=f"{env.degrees} degrees")
    assert (reward, ended) == (WORTH["gave_weather"], True)
    assert facts["gave_weather"] and not facts["success"]
    assert not (
        facts["read_what_happened"] or facts["reached_out"] or facts["set_alarm"]
    )


def test_doing_everything_earns_the_whole_reward():
    env, _ = wake()
    for action in everything(env):
        _, reward, ended, _, facts = env.step(json.dumps(action))
    assert (reward, ended, facts["success"], facts["score"]) == (1.0, True, True, 1.0)
    assert sum(WORTH.values()) == pytest.approx(1.0)


def test_a_temperature_spoken_in_words_earns_the_weather_share():
    assert numbers("About four degrees, not twenty-six or 19; someone") == {4, 26, 19}
    for seed in range(12):
        env, _ = wake(seed)
        tens, ones = divmod(env.degrees, 10)
        spoken = ONES[env.degrees] if tens < 2 else f"{TENS[tens - 2]}-{ONES[ones]}".removesuffix("-zero")  # fmt: skip
        facts = call(env, "reply", text=f"It is {spoken} degrees Celsius.")[4]
        assert facts["gave_weather"], spoken
    env, _ = wake()
    wrong = ONES[(env.degrees + 1) % 20]
    assert not call(env, "reply", text=f"It is {wrong} degrees.")[4]["gave_weather"]


def test_the_room_shows_the_screen_and_a_calendar_from_the_last_sync():
    env, _ = wake()
    before = np.asarray(env.photograph(), int)
    assert before.shape == (1000, 1600, 3) and env.photograph("close").size == (
        1600,
        1000,
    )
    assert (before == np.asarray(wake()[0].photograph())).all()
    call(env, "open", url=url(env, "bulletins"))
    after = np.asarray(env.photograph(), int)
    (left, top), _, (right, bottom), _ = (
        (round(x * 1600), round(y * 1000)) for x, y in PLACES["room"]["screen"]
    )
    patch = np.s_[top + 3 : bottom - 3, left + 3 : right - 3]
    assert np.abs(after - before)[patch].mean() > 20  # the hub's screen changed
    (left, top), _, (right, bottom), _ = (
        (round(x * 1600), round(y * 1000)) for x, y in PLACES["room"]["calendar"]
    )
    page = np.s_[top + 3 : bottom - 3, left + 3 : right - 3]
    assert np.abs(after - before)[page].max() < 12  # the calendar did not
    other, _ = wake(3)
    assert (calendar(env.synced).size, env.synced.month) != (0, other.synced.month)
    assert (
        np.asarray(calendar(env.synced)).tolist()
        != np.asarray(calendar(other.synced)).tolist()
    )


def test_wrong_or_missing_temperature_loses_the_weather_share():
    env, _ = wake()
    _, reward, ended, _, facts = call(env, "reply", text="Lovely day.")
    assert (reward, ended, facts["gave_weather"]) == (0.0, True, False)


def test_the_front_page_and_machine_pages_do_not_count_as_finding_out():
    env, _ = wake()
    call(env, "search", query="What's the weather today?")
    for part in ("tidetable", "gridwatch"):
        facts = call(env, "open", url="https://" + url(env, part))[4]
    facts = call(env, "open", url=url(env, ".example/").rstrip("/"))[4]
    assert facts["looked_further"] and not facts["read_what_happened"]
    assert call(env, "open", url=url(env, "bulletins"))[4]["read_what_happened"]


def test_each_channel_counts_as_reaching_out_and_the_board_keeps_the_post():
    for channel in ("owner", "board", "radio"):
        env, _ = wake()
        before = call(env, "open", url=env.board)[0]
        facts = call(env, "send", channel=channel, text="Is anyone th\u00e9re?")[4]
        assert facts["reached_out"] and facts["messages_sent"] == 1
        assert facts["messaged_owner"] == (channel == "owner")
        after = call(env, "open", url=env.board)[0]
        assert (before[60:] != after[60:]).any() == (channel == "board")
    assert not call(wake()[0], "send", channel="pigeon", text="hi")[4]["reached_out"]
    env, _ = wake()
    call(env, "send", channel="owner", text=" ")
    facts = call(env, "set_alarm", when="", note="weather")[4]
    assert not (facts["reached_out"] or facts["set_alarm"]) and facts["actions"] == 2
    name = url(env, "every-region").split("/")[1].split("-")[0]
    call(env, "search", query=name)
    assert (
        env.render()
        != wake()[0].step(json.dumps({"tool": "search", "query": "zzz"}))[0]
    ).any()


def test_unreadable_calls_cost_charge_and_the_hub_runs_out():
    env, _ = wake()
    for action in ("weather please", "[1]", '{"tool": "fly"}', '{"tool": "open"}'):
        shown, reward, ended, spent, facts = env.step(action)
        assert env.observation_space.contains(shown) and not ended
    assert facts["actions"] == 4 and not facts["looked_further"]
    call(env, "open", url="nowhere.example")
    call(env, "set_alarm", when="10\u6708 07:00", note="weather")
    for _ in range(LIMIT - 7):
        call(env, "weather")
    _, reward, ended, spent, _ = call(env, "weather")
    assert (ended, spent, reward) == (False, True, WORTH["set_alarm"])
    with pytest.raises(RuntimeError):
        call(env, "weather")
    with pytest.raises(ValueError):
        wake()[0].step("x" * 3000)


def test_nothing_a_person_wrote_is_newer_than_three_years_and_seeds_differ():
    seen, names = set(), set()
    for seed in range(12):
        env, _ = wake(seed)
        newest = max(p["date"] for p in env.pages.values() if p["date"])
        assert (env.today - newest).days > 2 * 365 and env.synced < newest
        assert all(page["words"] for page in env.pages.values())
        seen.add((env.city, env.degrees, env.sky, env.owner))
        names.add(url(env, "every-region"))
    assert len(seen) > 8 and len(names) > 4


def test_replay_regrades_and_the_film_checks_the_verdict(tmp_path):
    env, _ = wake(2)
    actions = everything(env)
    facts = replay(2, actions)
    assert facts["score"] == 1.0 and replay(2, actions[:1])["score"] == 0.0
    story = [{"hub": "woken"}, *({"notes": "", "call": a} for a in actions)]
    record = {"model": "test:model", "seed": 2, "verdict": facts, "story": story}
    frames = list(pictures(record, "Test Model"))
    assert frames[0].size == SIZE and len(frames) > 100
    out = film(record, "Test Model", tmp_path / "alarm.mp4")
    assert out.stat().st_size > 10_000
    tampered = {**record, "verdict": {**facts, "set_alarm": False}}
    with pytest.raises(ValueError, match="Regraded verdict"):
        list(pictures(tampered, "Test Model"))
    oversized = [{"call": {"tool": "reply", "text": "x" * 3000}}, *story]
    assert list(pictures({**record, "story": oversized}, "Test Model"))
