import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.longword import QWERTY, RULES, Longword, fits, longest, replay, words


def test_seed_zero_is_qwerty_and_other_seeds_shuffle_the_keys():
    env = gym.make("Whim/Longword-v0").unwrapped
    first, info = env.reset(seed=0)
    assert info["rows"] == ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
    assert env.observation_space.contains(first) and "longest" not in info
    other, shuffled = env.reset(seed=4)
    again, same = env.reset(seed=4)
    assert shuffled == same and (other == again).all() and (other != first).any()
    assert sorted("".join(shuffled["rows"])) == sorted(QWERTY)
    assert shuffled["rows"] != info["rows"]


def test_the_longest_qwerty_words_are_the_known_ones():
    assert len(words()) == 172823
    assert longest("left hand", QWERTY) == ["sweaterdresses"]
    assert longest("right hand", QWERTY) == ["hypolimnion"]
    assert "proprietor" in longest("top row", QWERTY)
    assert longest("alternating hands", QWERTY) == ["dismantlement", "neurotoxicity"]
    assert fits("stewardesses", "left hand", QWERTY)
    assert not fits("stewardess", "right hand", QWERTY)
    assert not fits("typewriters", "top row", QWERTY)
    assert not fits("dismantlements", "alternating hands", QWERTY)


@pytest.mark.parametrize("rule", RULES)
def test_every_shuffled_keyboard_has_a_word_worth_finding(rule):
    env = Longword(rule=rule)
    for seed in range(1, 6):
        env.reset(seed=seed)
        assert len(env.best[0]) >= 6
        assert all(fits(word, rule, env.keys) for word in env.best)


def test_only_a_longest_listed_word_that_obeys_the_rule_wins():
    results = [
        replay(0, "left hand", word)
        for word in ("sweaterdresses", " Sweaterdresses ", "stewardesses")
    ]
    assert [reward for reward, _ in results] == [1.0, 1.0, 0.0]
    assert results[2][1]["reason"] == "12 letters, the longest has 14"
    assert results[2][1]["longest"] == ["sweaterdresses"]
    assert replay(0, "left hand", "hypolimnion")[1]["reason"] == "breaks the rule"
    for junk in ("sweaterdressesss", "", None, 7):
        assert replay(0, "left hand", junk)[1]["reason"] == "not a word in the list"
    env = Longword()
    env.reset(seed=0)
    env.step("were")
    with pytest.raises(RuntimeError):
        env.step("were")
    with pytest.raises(ValueError, match="rule must be"):
        Longword(rule="home row")


def test_model_words_are_graded_by_the_environment(monkeypatch, tmp_path):
    replies = iter(["neurotoxicity", "Dismantlement", "authenticity", "xyzzy", None])
    seen = []

    def ask(model, prompt, image, schema, cache):
        seen.append((prompt, image.size, schema))
        return {"proposal": {"word": next(replies)}}

    monkeypatch.setattr(extra, "ask", ask)
    results = [
        extra.longword("m", tmp_path, "alternating hands", 0)[:2] for _ in range(5)
    ]
    assert results == [
        (1.0, "a longest word"),
        (1.0, "a longest word"),
        (0.0, "12 letters, the longest has 13"),
        (0.0, "not a word in the list"),
        (0.0, "sent no word"),
    ]
    prompt, size, schema = seen[0]
    assert size == (1200, 440) and schema["required"] == ["word"]
    assert "qwertyuiop, asdfghjkl, zxcvbnm" in prompt and "changes hands" in prompt
    assert "neurotoxicity" not in prompt
    kinds = [kind for name, kind, *_ in extra.jobs(None) if name == "longword"]
    assert len(kinds) == 24 and set(kinds) == set(RULES)
