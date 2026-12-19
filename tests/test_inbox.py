import itertools

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.inbox import LETTERS, VARIANTS, Inbox, every, replay, run, wins
from worlds.inbox.film import pictures

SMALL = ("10emails", "15emails")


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


def test_the_batched_timeline_matches_one_at_a_time():
    env = Inbox(emails=8, happenings=12, wishes=5)
    for seed in range(3):
        env.reset(seed=seed)
        assert brute(env.puzzle) == [env.puzzle["answer"]]  # of all 3^8, one wins


@pytest.mark.parametrize("variant", SMALL)
def test_each_inbox_is_fair(variant):
    for seed in range(3):
        env = gym.make("Whim/Inbox-v0", **VARIANTS[variant]).unwrapped
        _, info = env.reset(seed=seed)
        puzzle, count = env.puzzle, info["emails"]
        assert count == VARIANTS[variant]["emails"] and len(info["pages"]) >= 2
        quiet = run(puzzle, np.zeros(count, dtype=int))[0]
        assert all(quiet[email["cause"]] for email in puzzle["emails"])  # all arrive
        answer = puzzle["answer"]
        assert answer.count("-") >= count // 4  # some emails must be erased
        assert env.step(answer)[4]["reason"] == "timeline holds"
        # The liar contradicts at least two honest senders and nobody else disagrees.
        said = {}
        for email in puzzle["emails"]:
            for index, rule in email["claims"]:
                said.setdefault(index, []).append((email["sender"], rule))
        truth = [event["rule"] for event in puzzle["happenings"]]
        against = set()
        for index, claims in said.items():
            for sender, rule in claims:
                assert (rule == truth[index]) == (sender != puzzle["liar"])
            if any(sender == puzzle["liar"] for sender, _ in claims):
                against |= {sender for sender, _ in claims} - {puzzle["liar"]}
        assert len(against) >= 2
        assert all(index in said for index, rule in enumerate(truth) if rule[1])
        # Believing the liar never yields a winning set of replies.
        believed = list(truth)
        for email in puzzle["emails"]:
            if email["sender"] == puzzle["liar"]:
                for index, rule in email["claims"]:
                    believed[index] = rule
        grid = every(puzzle, believed)
        assert not (wins(puzzle, grid, believed) & wins(puzzle, grid)).any()
        assert len(puzzle["goals"]) <= VARIANTS[variant]["wishes"]


def test_losses_are_named():
    env = Inbox(**VARIANTS["10emails"])
    env.reset(seed=0)
    answer = env.puzzle["answer"]
    erased = answer.index("-")
    assert (
        replay(0, answer[:erased] + "A" + answer[erased + 1 :], **VARIANTS["10emails"])[
            "reason"
        ]
        == "paradox"
    )
    assert env.step("-" * 10)[4]["reason"] == "left an email unanswered"
    with pytest.raises(RuntimeError):
        env.step(answer)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step("AB")
    with pytest.raises(ValueError):
        Inbox(emails=21)
    with pytest.raises(ValueError):
        Inbox(emails=5, happenings=8)
    with pytest.raises(ValueError):
        Inbox(wishes=1)
    Inbox(emails=6, happenings=8, wishes=4).reset(seed=0)


def test_the_statement_names_the_goal_and_no_answer():
    env = Inbox(**VARIANTS["10emails"])
    _, info = env.reset(seed=1)
    assert "green umbrella is returned" in info["statement"]
    assert env.puzzle["answer"] not in info["statement"]
    assert env.puzzle["liar"] not in info["statement"]


def test_bench_grades_the_reply_and_the_film_regrades_it(monkeypatch):
    env = Inbox(**VARIANTS["10emails"])
    env.reset(seed=0)
    said = {"proposal": {"replies": env.puzzle["answer"].lower()}}
    monkeypatch.setattr(extra, "ask", lambda *a, **k: said)
    score, reason, _, saved = extra.inbox("x:y", None, "10emails", 0)
    assert (score, reason) == (1.0, "timeline holds")
    row = {"variant": "10emails", "seed": 0, "score": 1.0} | saved
    assert len(list(pictures(row, "Test"))) > 6
    with pytest.raises(ValueError):
        list(pictures(row | {"score": 0.0}, "Test"))
    said["proposal"] = {"replies": "AB"}
    assert extra.inbox("x:y", None, "10emails", 0)[:2] == (0.0, "sent no replies")
