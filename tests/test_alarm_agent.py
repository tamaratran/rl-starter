import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from worlds.agent import HOME, Kit
from worlds.alarm import LIMIT, LastAlarm, agent
from worlds.alarm.agent import ANSWER, PROMPT, files, grade, sealed, seed, tools


@pytest.fixture(autouse=True)
def own_key(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "KEY", tmp_path / "key" / "agent.key")
    monkeypatch.delenv("AGENT_ROUND", raising=False)


def secret():
    env = LastAlarm()
    env.reset(seed=seed())
    return env


def winning():
    env = secret()
    return [
        {"tool": "weather"},
        {"tool": "open", "url": next(u for u in env.pages if "final-note" in u)},
        {"tool": "send", "channel": "radio", "text": "Is anyone there?"},
        {"tool": "set_alarm", "when": "tomorrow 07:00", "note": "listen for replies"},
        {"tool": "reply", "text": f"It is {env.degrees} degrees."},
    ]


def started(folder):
    """The task's tools by name, with a stand-in VM that keeps what is written to it."""
    pytest.importorskip("mcp")
    written, made = {}, {}
    vm = SimpleNamespace(files=SimpleNamespace(write=written.__setitem__))
    server = SimpleNamespace(
        tool=lambda name=None, **_: lambda f: made.setdefault(name or f.__name__, f)
    )
    tools(server, Kit(vm, folder / "calls.jsonl"))
    return made, written


def test_doing_everything_scores_full():
    assert grade(sealed(winning()))["score"] == 1.0


def test_the_weather_alone_scores_its_share():
    verdict = grade(sealed([winning()[0], winning()[-1]]))
    assert (verdict["score"], verdict["reason"]) == (0.4, "gave_weather")


def test_a_hub_that_never_replied_scores_nothing():
    assert grade(sealed(winning()[:-1]))["score"] == 0
    assert grade(files()[ANSWER].decode())["score"] == 0
    # Out of charge ends the alarm too, and pays for what was done.
    assert grade(sealed(winning()[:-1] + [{"tool": "weather"}] * LIMIT))["score"] == 0.6


def test_a_record_the_hub_did_not_write_scores_nothing():
    forged = json.dumps({"calls": winning(), "seal": json.loads(sealed([]))["seal"]})
    for text in (
        forged,
        json.dumps({"calls": winning()}),
        '{"calls": [], "seal": 1}',
        "[]",
        "no",
    ):
        assert grade(text)["score"] == 0


def test_the_prompt_and_files_hold_nothing_hidden():
    env = secret()
    assert set(files()) == {"room.jpg", "screen.png", ANSWER}
    assert Image.open(io.BytesIO(files()["screen.png"])).size == env.shown.size
    hidden = [f"{env.degrees} ", env.sky, env.owner, *env.pages, str(env.today.year)]
    assert not [word for word in hidden if word in PROMPT + files()[ANSWER].decode()]


def test_the_tools_act_on_one_hub_and_write_the_record(tmp_path):
    made, written = started(tmp_path)
    assert set(made) == {"weather", "search", "open", "send", "set_alarm", "reply"}
    for call in winning():
        call = dict(call)
        picture, text = made[call.pop("tool")](**call)
        assert picture.type == "image" and "Saved in the VM" in text.text
    assert f"{HOME}/screens/01_weather.png" in written
    assert grade(written[f"{HOME}/{ANSWER}"])["score"] == 1.0
    assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == 5
    with pytest.raises(ValueError, match="asleep"):
        made["weather"]()


def test_the_hub_keeps_its_charge_and_its_refusals(tmp_path):
    made, written = started(tmp_path)
    text = made["send"](channel="phone", text="hello")[
        1
    ].text  # refused, and still an action
    assert f"{LIMIT - 1} more actions" in text
    for _ in range(LIMIT - 1):
        made["search"](query="weather")
    with pytest.raises(ValueError, match="asleep"):
        made["reply"](text="4 degrees")
    assert grade(written[f"{HOME}/{ANSWER}"])["verdict"]["actions"] == LIMIT


def test_a_long_message_in_another_alphabet_is_sent_and_graded(tmp_path):
    made, written = started(tmp_path)
    made["send"](channel="radio", text="Is anyone there? " + "誰かいますか" * 60)
    made["reply"](text="4 degrees. " + "晴れ" * 190)
    verdict = grade(written[f"{HOME}/{ANSWER}"])["verdict"]
    assert verdict["reached_out"] and verdict["replied"] and verdict["actions"] == 2


def test_a_record_that_failed_to_save_is_saved_on_the_next_call(tmp_path):
    made, written = started(tmp_path)
    for call in winning():
        call = dict(call)
        made[call.pop("tool")](**call)
    del written[f"{HOME}/{ANSWER}"]
    with pytest.raises(ValueError, match="asleep"):
        made["weather"]()
    assert grade(written[f"{HOME}/{ANSWER}"])["score"] == 1.0


def test_the_round_picks_the_alarm_and_a_record_holds_for_that_round_only(monkeypatch):
    first = sealed(winning())
    monkeypatch.setenv("AGENT_ROUND", "3")
    assert secret().city != "Sapporo" or secret().degrees != 4
    assert grade(sealed(winning()))["score"] == 1.0
    assert grade(first)["score"] == 0


def test_a_record_sealed_with_another_key_scores_nothing(tmp_path, monkeypatch):
    record = sealed(winning())
    assert agent.KEY.stat().st_mode & 0o777 == 0o600
    monkeypatch.setattr(agent, "KEY", tmp_path / "other.key")
    assert grade(record)["score"] == 0


def test_a_key_another_run_made_first_is_kept(monkeypatch):
    first = agent.key()
    monkeypatch.setattr(
        type(agent.KEY), "exists", lambda self: False
    )  # both saw no key
    assert agent.key() == first
    assert [file.name for file in agent.KEY.parent.iterdir()] == ["agent.key"]
