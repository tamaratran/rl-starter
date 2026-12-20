"""Tests for the Phish (Whim/Phish-v0) phishing triage environment."""

from __future__ import annotations

import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.phish import EMAIL_COUNT, INSPECT_BUDGET, LIMIT, Phish, solve
from worlds.phish.film import film


def test_all_companies_and_vectors_appear():
    companies = set()
    vectors = set()
    for seed in range(30):
        env = Phish()
        env.reset(seed=seed)
        assert len(env.emails) == EMAIL_COUNT
        companies.add(env.company.name)
        for mail in env.emails:
            vectors.add(mail.vector)
    assert len(companies) == 4
    assert {
        "legit-esp-relay",
        "legit-forwarded-spf-softfail",
        "legit-urgent-cfo",
        "legit-spf-fail-dkim-aligned",
        "legit-urgent-pagerduty",
        "subdomain-spoof",
        "url-userinfo-trap",
        "s3-credential-harvester",
        "reply-to-hijack",
        "open-redirect-phish",
        "dmarc-alignment-spoof",
        "punycode-homograph",
        "lookalike-domain",
        "bec-display-spoof",
        "malicious-attachment",
        "oauth-consent-phish",
        "hijacked-thread",
    } <= vectors


def test_headers_hidden_until_inspected_and_budget_enforced():
    env = Phish()
    _, info = env.reset(seed=0)
    assert info["inspections_left"] == INSPECT_BUDGET
    assert "headers" not in info["emails"][0]

    for idx in range(1, INSPECT_BUDGET + 1):
        _, reward, ended, truncated, info = env.step(f"inspect {idx}")
        assert (reward, ended, truncated) == (0.0, False, False)
        assert info["emails"][idx - 1]["inspected"] is True
        assert "dkim_domain" in info["emails"][idx - 1]["headers"]

    assert info["inspections_left"] == 0
    # 7th unique inspect must be refused and keep headers hidden
    _, _, _, _, info = env.step(f"inspect {INSPECT_BUDGET + 1}")
    assert info["emails"][INSPECT_BUDGET]["inspected"] is False
    assert "headers" not in info["emails"][INSPECT_BUDGET]


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 7])
def test_reference_solver_wins_within_inspection_and_step_budget(seed):
    env = gym.make("Whim/Phish-v0")
    _, info = env.reset(seed=seed)
    assert info["triaged"] == 0
    actions = solve(env.unwrapped)
    assert len(actions) <= LIMIT
    for action in actions:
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


@pytest.mark.parametrize("count", [5, 6, 7, 8])
def test_smaller_inboxes_reset_cleanly(count):
    env = Phish(count=count)
    _, info = env.reset(seed=0)
    assert info["total"] == count
    assert len(env.emails) == count
