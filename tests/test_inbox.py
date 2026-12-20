import itertools

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.inbox import (
    LETTERS,
    VARIANTS,
    Inbox,
    book,
    claim,
    replay,
    run,
    suspects,
    view,
    wins,
)
from worlds.inbox.film import pictures

SMALL = ("12emails", "16emails")


def brute(puzzle):
    """Every winning set of replies, one timeline at a time, without the batched code."""
    found = []
    for choices in itertools.product(range(3), repeat=len(puzzle["emails"])):
        sent = {(m, k): choices[m] == k for m in range(len(choices)) for k in (1, 2)}
        happened = []
        for event in puzzle["happenings"]:
            kind, parts = event["rule"]
            values = [
                (sent[i] if where == "reply" else happened[i]) == wanted
                for where, i, wanted in parts
            ]
            test = {"all": all(values), "any": any(values), "one": sum(values) == 1}
            happened.append(test[kind] if parts else True)
        ok = all(happened[i] == wanted for i, wanted in puzzle["goals"])
        for m, email in enumerate(puzzle["emails"]):
            there = happened[email["cause"]]
            ok &= bool(there) == bool(choices[m])
            quoted = email["options"][choices[m] - 1]["quotes"] if choices[m] else None
            if quoted is not None:
                ok &= happened[puzzle["emails"][quoted]["cause"]]
        if ok:
            found.append("".join(LETTERS[c] for c in choices))
    return found


def test_the_grader_agrees_with_a_plain_one_on_every_way_to_answer():
    env = Inbox(emails=9, happenings=12, batches=(6, 3))
    env.reset(seed=0)
    winners = brute(env.puzzle)
    assert env.puzzle["answer"] in winners
    for choices in ("-" * 9, "A" * 9, *winners[:3]):
        assert wins(env.puzzle, [LETTERS.index(c) for c in choices]) == (
            choices in winners
        )


def open_ways(puzzle, number, upto, low, answer, liars):
    """Ways to answer emails low..upto that can still end well if `liars` are the liars.

    Only what the others have explained in the first `upto` emails is used, and
    replies to emails still to come are left open.
    """
    emails = puzzle["emails"]
    told = {
        i: rule
        for email in emails[:upto]
        if email["sender"] not in liars
        for i, rule in email["claims"]
        if puzzle["due"][i] <= number
    }
    later = sorted(
        {
            i[0]
            for rule in told.values()
            for where, i, _ in rule[1]
            if where == "reply" and i[0] >= upto
        }
    )
    ways = set()
    for new in itertools.product(range(3), repeat=upto - low):
        for ghost in itertools.product(range(3), repeat=len(later)):
            choices = dict(enumerate([LETTERS.index(c) for c in answer[:low]]))
            choices |= dict(zip(range(low, upto), new)) | dict(zip(later, ghost))
            happened = {}
            for index in sorted(told):
                kind, parts = told[index]
                values = [
                    (choices[i[0]] == i[1] if where == "reply" else happened[i])
                    == wanted
                    for where, i, wanted in parts
                ]  # KeyError here would mean a rule rests on something unexplained
                test = {"all": all(values), "any": any(values), "one": sum(values) == 1}
                happened[index] = test[kind] if parts else True
            ok = all(happened[i] == w for i, w in puzzle["goals"] if i in happened)
            for m in range(upto):
                ok &= happened[emails[m]["cause"]] == bool(choices[m])
                quoted = (
                    emails[m]["options"][choices[m] - 1]["quotes"]
                    if choices[m]
                    else None
                )
                if quoted is not None and quoted < upto:
                    ok &= happened[emails[quoted]["cause"]]
            if ok:
                ways.add("".join(LETTERS[c] for c in new))
                break
    return ways


def test_each_batch_has_one_answer_safe_whoever_the_liars_are():
    env = Inbox()
    for seed in range(len(book()[12])):
        env.reset(seed=seed)
        puzzle, answer, low = env.puzzle, env.puzzle["answer"], 0
        for number, size in enumerate(puzzle["batches"]):
            high = low + size
            pairs = suspects(view(puzzle, high))
            ways = [open_ways(puzzle, number, high, low, answer, p) for p in pairs]
            assert set.intersection(*ways) == {answer[low:high]}
            if number == 0:  # nobody can tell yet, and a guess leaves a choice
                assert len(pairs) == 4 and all(len(w) > 1 for w in ways)
            low = high
        assert pairs == [tuple(sorted(puzzle["liars"]))]


@pytest.mark.parametrize("variant", SMALL)
def test_each_inbox_is_fair(variant):
    for seed in range(3):
        env = gym.make("Whim/Inbox-v0", **VARIANTS[variant]).unwrapped
        _, info = env.reset(seed=seed)
        puzzle, count = env.puzzle, VARIANTS[variant]["emails"]
        assert info["emails"] == VARIANTS[variant]["batches"][0]
        quiet = run(puzzle, np.zeros(count, dtype=int))[0]
        assert all(quiet[email["cause"]] for email in puzzle["emails"])  # all arrive
        years = [email["year"] for email in puzzle["emails"]]
        assert years != sorted(years)  # they do not reach you in the order sent
        answer = puzzle["answer"]
        assert answer.count("-") >= count // 5  # some emails must be erased
        assert env.step(answer)[4]["reason"] == "timeline holds"
        # Two liars. The first batch leaves four pairs they could be; the whole inbox one.
        liars = puzzle["liars"]
        assert len(set(liars)) == 2 and "You, later" not in liars
        assert suspects(puzzle) == [tuple(sorted(liars))]
        first = suspects(view(puzzle, puzzle["batches"][0]))
        assert len(first) == 4 and tuple(sorted(liars)) in first
        said = {}
        for email in puzzle["emails"]:
            for index, rule in email["claims"]:
                said.setdefault(index, []).append((email["sender"], rule))
        truth = [event["rule"] for event in puzzle["happenings"]]
        for index, claims in said.items():
            for sender, rule in claims:
                assert (rule == truth[index]) == (sender not in liars)
        assert sorted(said) == list(range(len(truth)))  # every happening is explained
        # The answer does not also work for someone who believes a liar.
        for trusted in (liars[:1], liars[1:], liars):
            believed = list(truth)
            for email in puzzle["emails"]:
                if email["sender"] in trusted:
                    for index, rule in email["claims"]:
                        believed[index] = rule
            assert not wins(puzzle, [LETTERS.index(c) for c in answer], believed)


def test_batches_load_in_turn_and_replies_are_final():
    env = Inbox()
    _, info = env.reset(seed=0)
    answer, shown = env.puzzle["answer"], len(info["pages"])
    assert "Batch 1 of 3" in info["statement"] and "#1 to #6" in info["statement"]
    with pytest.raises(ValueError):
        env.step("ABC" + answer[3:6])
    _, reward, done, _, info = env.step(answer[:6])
    assert (reward, done, info["emails"]) == (0.0, False, 3)
    assert f"so far, to #1 onwards: {answer[:6]}" in info["statement"]
    assert len(info["pages"]) >= shown
    env.step(answer[6:9])
    *_, done, _, verdict = env.step(answer[9:])
    assert done and verdict["reason"] == "timeline holds"
    assert replay(0, answer, **VARIANTS["12emails"])["success"]


def test_losses_are_named():
    env = Inbox(**VARIANTS["12emails"])
    env.reset(seed=0)
    answer = env.puzzle["answer"]
    erased = answer.index("-")
    assert (
        replay(0, answer[:erased] + "A" + answer[erased + 1 :], **VARIANTS["12emails"])[
            "reason"
        ]
        == "paradox"
    )
    assert env.step("-" * 12)[4]["reason"] == "left an email unanswered"
    with pytest.raises(RuntimeError):
        env.step(answer)
    env.reset(seed=0)
    *_, done, _, verdict = env.step("AB")  # the wrong number of replies loses at once
    assert done and verdict == {
        "success": False,
        "reason": "sent 2 replies to 6 new emails",
    }
    with pytest.raises(RuntimeError):
        env.step(answer[:6])
    with pytest.raises(ValueError):
        Inbox(emails=21)
    with pytest.raises(ValueError):
        Inbox(emails=8, happenings=12)
    with pytest.raises(ValueError):
        Inbox(batches=(5, 4, 3))
    with pytest.raises(ValueError):
        Inbox(batches=(6, 3))
    with pytest.raises(ValueError):  # the liars are only told apart in a later batch
        Inbox(batches=(12,))
    with pytest.raises(ValueError):
        Inbox(emails=18, batches=(12, 3, 3))


def test_the_statement_names_the_goal_and_no_answer():
    env = Inbox(**VARIANTS["12emails"])
    _, info = env.reset(seed=1)
    assert "green umbrella is returned" in info["statement"]
    assert env.puzzle["answer"] not in info["statement"]
    assert "exactly two senders are wrong" in info["statement"]


def test_what_senders_write_reads_as_mail_and_keeps_each_rule_apart():
    env = Inbox()
    env.reset(seed=0)
    puzzle = env.puzzle
    parts = [("reply", (0, 1), True), ("happening", 0, False)]
    written = {kind: claim(puzzle, 2, (kind, parts)) for kind in ("all", "any", "one")}
    assert len(set(written.values())) == 3
    for text in written.values():
        assert "you send reply A to #1" in text and "(1)" not in text
        assert puzzle["happenings"][0]["name"][1] in text
    assert "exactly one" in claim(puzzle, 0, ("one", parts))
    assert "whatever you send" in claim(puzzle, 0, ("all", []))
    assert claim(puzzle, 0, ("all", parts)) != claim(puzzle, 0, ("all", parts[:1]))


def test_bench_asks_once_a_batch_and_the_film_regrades_it(monkeypatch):
    env = Inbox(**VARIANTS["12emails"])
    env.reset(seed=0)
    answer, asked = env.puzzle["answer"], []

    def ask(model, prompt, pictures, schema, cache):
        low = sum(VARIANTS["12emails"]["batches"][: len(asked)])
        asked.append(prompt)
        size = VARIANTS["12emails"]["batches"][len(asked) - 1]
        return said | {"proposal": {"replies": answer[low : low + size].lower()}}

    said = {"input_tokens": 1, "output_tokens": 1, "cost": 0.5, "seconds": 1.0}
    monkeypatch.setattr(extra, "ask", ask)
    score, reason, reply, saved = extra.inbox("x:y", None, "12emails", 0)
    assert (score, reason, len(asked)) == (1.0, "timeline holds", 3)
    assert reply["cost"] == 1.5 and saved == {"replies": answer}
    assert "Batch 2 of 3" in asked[1] and answer[:6] in asked[1]
    row = {"variant": "12emails", "seed": 0, "score": 1.0} | saved
    assert len(list(pictures(row, "Test"))) > 6
    with pytest.raises(ValueError):
        list(pictures(row | {"score": 0.0}, "Test"))
    monkeypatch.setattr(
        extra, "ask", lambda *a, **k: said | {"proposal": {"replies": "AB"}}
    )
    assert extra.inbox("x:y", None, "12emails", 0)[:2] == (0.0, "sent no replies")
