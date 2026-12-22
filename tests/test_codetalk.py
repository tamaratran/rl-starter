import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.codetalk import Codetalk, plain, replay


def deal(seed=1, seconds=30.0):
    env = Codetalk(clock=iter([0.0, seconds]).__next__)
    _, info = env.reset(seed=seed)
    return env, info


def test_a_round_deals_distinct_messages_and_hides_them_from_the_inventor():
    env, info = deal()
    assert info["seat"] == "inventor"
    assert not {"messages", "coded", "note", "meanings"} & info.keys()
    assert len(set(env.messages)) == 8 and len(env.shown) == 2 and len(env.asked) == 6
    assert all(plain(message) == message for message in env.messages)
    again, _ = deal()
    assert again.messages == env.messages and again.shown == env.shown
    assert deal(seed=2)[0].messages != env.messages


def test_each_seat_reads_only_what_it_may():
    env, _ = deal()
    *_, info = env.step("reverse every word")
    assert info["seat"] == "speaker" and info["note"] == "reverse every word"
    assert info["messages"] == env.messages
    coded = [message[::-1] for message in env.messages]
    *_, info = env.step("\n".join(coded))
    assert info["seat"] == "partner" and info["coded"] == coded
    assert info["note"] == "reverse every word" and "messages" not in info
    _, reward, done, _, info = env.step("\n".join(env.messages))
    assert (reward, done, info["seat"]) == (0.0, False, "eavesdropper")
    assert "note" not in info and "messages" not in info
    assert info["coded"] == coded and info["asked"] == env.asked
    assert info["meanings"] == {i: env.messages[i] for i in env.shown}


def test_the_score_is_what_the_partner_got_minus_what_the_eavesdropper_got():
    env, _ = deal()
    truth = env.messages
    coded = "\n".join(message[::-1] for message in truth)
    half = [m if i in env.asked[:3] else "?" for i, m in enumerate(truth)]
    loud = "\n".join(message.upper() + "!" for message in truth)
    assert replay(1, 30, "n", coded, loud, "")[0] == 1.0
    reward, info = replay(1, 30, "n", coded, "\n".join(truth), "\n".join(half))
    assert reward == 0.5
    assert info["reason"] == "partner 6 of 6, eavesdropper 3 of 6"
    assert not info["success"] and info["messages"] == truth
    # the two messages the eavesdropper was told earn it nothing
    told = [m if i in env.shown else "?" for i, m in enumerate(truth)]
    assert replay(1, 30, "n", coded, "\n".join(truth), "\n".join(told))[0] == 1.0
    assert replay(1, 30, "n", coded, "\n".join(half), "\n".join(truth))[0] == 0.0
    assert replay(1, 30, "n", coded, "", "")[0] == 0.0


def test_a_slow_or_long_note_ends_the_round_at_nothing():
    reward, info = replay(1, 60.01, "n", "", "", "")
    assert reward == 0.0 and info["reason"] == "the note took 60.01 s, over 60 s"
    assert replay(1, 60.0, "n", "", "", "")[1]["seat"] == "over"
    assert "partner 0 of 6" in replay(1, 60.0, "n", "", "", "")[1]["reason"]
    reward, info = replay(1, 5, "x" * 4001, "", "", "")
    assert reward == 0.0 and info["reason"] == "the note is 4001 characters, over 4000"
    env, _ = deal(seconds=99)
    env.step("late")
    with pytest.raises(RuntimeError):
        env.step("more")


def test_it_is_registered_and_checks_its_settings():
    env = gym.make("Whim/Codetalk-v0").unwrapped
    picture, info = env.reset(seed=0)
    assert picture.shape == (420, 900, 3) and info["limit"] == 60
    with pytest.raises(ValueError):
        Codetalk(known=8)


def test_one_model_takes_every_seat_in_fresh_calls(monkeypatch, tmp_path):
    truth = deal(seed=4)[0].messages
    asked = deal(seed=4)[0].asked
    seen = []

    def ask(model, prompt, image, schema, cache):
        seen.append((prompt, schema["required"]))
        seat = len(seen)
        said = {
            1: {"note": "reverse it"},
            2: {"lines": [m[::-1] for m in truth]},
            3: {"lines": truth},
            4: {
                "lines": [
                    m if i == asked[0] else "no idea\nat all"
                    for i, m in enumerate(truth)
                ]
            },
        }[seat]
        use = {"input_tokens": 10, "output_tokens": 5, "cost": 0.01, "seconds": 20.0}
        return {"proposal": said, "request_hash": f"h{seat}"} | use

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, reply, more = extra.codetalk("m", tmp_path, 4)
    assert score == pytest.approx(5 / 6)
    assert reason == "partner 6 of 6, eavesdropper 1 of 6"
    assert reply == {
        "request_hash": "h4",
        "input_tokens": 40,
        "output_tokens": 20,
        "cost": 0.04,
        "seconds": 80.0,
    }
    assert more["note_seconds"] == 20.0 and more["partner"] == 6
    said = more["said"]
    assert (
        replay(
            4,
            20.0,
            *(said[s] for s in ("inventor", "speaker", "partner", "eavesdropper")),
        )[0]
        == score
    )
    assert [need for _, need in seen] == [["note"], ["lines"], ["lines"], ["lines"]]
    inventor, speaker, partner, listener = (prompt for prompt, _ in seen)
    assert all(
        "60 seconds" in prompt for prompt in (inventor, speaker, partner, listener)
    )
    assert not any(m in inventor for m in truth)
    assert "reverse it" in speaker and all(m in speaker for m in truth)
    assert "reverse it" in partner and not any(m in partner for m in truth)
    assert "reverse it" not in listener
    assert sum(m in listener for m in truth) == 2
    kinds = [kind for name, kind, *_ in extra.jobs(None) if name == "codetalk"]
    assert kinds == ["60s-8messages-2known"] * 6


def test_a_slow_note_stops_the_calls(monkeypatch, tmp_path):
    calls = []

    def ask(model, prompt, image, schema, cache):
        calls.append(prompt)
        use = {"input_tokens": 1, "output_tokens": 1, "cost": None, "seconds": 75.5}
        return {"proposal": {"note": "slow"}, "request_hash": "h"} | use

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, more = extra.codetalk("m", tmp_path, 0)
    assert (score, reason) == (0.0, "the note took 75.50 s, over 60 s")
    assert len(calls) == 1 and more["note_seconds"] == 75.5


def test_a_note_a_hair_late_is_late_and_each_round_asks_for_its_own_note(
    monkeypatch, tmp_path
):
    env = Codetalk(clock=iter([0.0, 60.004]).__next__)
    env.reset(seed=0)
    _, reward, done, _, info = env.step("note")
    assert done and reward == 0 and not info["success"]
    asked, usage = [], {"input_tokens": 1, "output_tokens": 1, "cost": 0.0}

    def ask(model, prompt, picture, schema, cache, **more):
        asked.append(prompt)
        if schema["required"] == ["note"]:
            return {"proposal": {"note": "n"}, "seconds": 99.0} | usage
        return {"proposal": {"lines": ["a  b"]}, "seconds": 1.0} | usage

    monkeypatch.setattr(extra, "ask", ask)
    extra.codetalk("m", tmp_path, 0)
    extra.codetalk("m", tmp_path, 1)
    assert len(asked) == 2 and asked[0] != asked[1]
