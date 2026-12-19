"""Tests for the Phish (Whim/Phish-v0) phishing triage environment."""

from __future__ import annotations

import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.phish import LIMIT, Phish, solve
from worlds.phish.film import film


def test_all_companies_and_vectors_appear():
    companies = set()
    vectors = set()
    for seed in range(25):
        env = Phish()
        env.reset(seed=seed)
        companies.add(env.company.name)
        for mail in env.emails:
            vectors.add(mail.vector)
    assert len(companies) == 4
    assert {
        "legit",
        "lookalike-domain",
        "subdomain-spoof",
        "bec-display-spoof",
        "reply-to-auth-fail",
        "malicious-attachment",
        "hijacked-thread",
    } <= vectors


def test_headers_hidden_until_inspected():
    env = Phish()
    _, info = env.reset(seed=0)
    assert "headers" not in info["emails"][0]
    assert info["emails"][0]["inspected"] is False

    _, reward, ended, truncated, info = env.step("inspect 1")
    assert (reward, ended, truncated) == (0.0, False, False)
    assert info["emails"][0]["inspected"] is True
    assert "spf" in info["emails"][0]["headers"]
    assert "link_href" in info["emails"][0]["headers"]


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 7])
def test_reference_solver_wins_with_perfect_precision_and_recall(seed):
    env = gym.make("Whim/Phish-v0")
    _, info = env.reset(seed=seed)
    assert info["triaged"] == 0
    for action in solve(env.unwrapped):
        _, reward, ended, truncated, info = env.step(action)
    assert (reward, ended, truncated, info["success"]) == (1.0, True, False, True)
    assert info["precision"] == 1.0
    assert info["recall"] == 1.0
    assert info["false_positives"] == 0
    assert info["false_negatives"] == 0


def test_batch_triage_and_wrong_answer_fails():
    env = Phish()
    env.reset(seed=4)
    truth = "".join("Q" if m.is_phish else "A" for m in env.emails)
    _, reward, ended, truncated, info = env.step(f"triage {truth}")
    assert (reward, ended, truncated, info["success"]) == (1.0, True, False, True)

    env.reset(seed=4)
    wrong = ("A" if truth[0] == "Q" else "Q") + truth[1:]
    _, reward, ended, truncated, info = env.step(f"triage {wrong}")
    assert (reward, ended, truncated, info["success"]) == (0.0, True, False, False)
    assert info["correct"] == len(env.emails) - 1


def test_step_limit_truncates():
    env = Phish()
    env.reset(seed=0)
    for step in range(LIMIT):
        _, reward, ended, truncated, info = env.step("open 1")
        assert reward == 0.0
        assert not ended
        assert truncated == (step == LIMIT - 1)
    assert info["success"] is False
    assert info["false_positives"] == 0


def test_film_writes_mp4(tmp_path):
    out = film(tmp_path / "phish.mp4", seed=0)
    assert out.exists() and out.stat().st_size > 10_000
