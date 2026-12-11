import json
from pathlib import Path

import pytest

pytest.importorskip("PIL")
pytest.importorskip("shapely")

from worlds.headless import replay
from worlds.spacewalk import Spacewalk
from worlds.spacewalk.policy_search import check, control, evaluate, layouts

RESULTS = Path(__file__).resolve().parents[1] / "evals" / "spacewalk"


def test_practice_and_both_test_sets_have_distinct_layouts():
    practice, first, final = layouts(320731)
    assert len(practice) == 12 and len(first) == len(final) == 100
    pairs = set()
    with Spacewalk() as env:
        for seed in practice + first + final:
            env.reset(seed=seed)
            pair = (env.airlock, env.panel)
            assert pair not in pairs
            pairs.add(pair)


def test_first_matching_rule_and_validation():
    rules = check(
        [{"when": "-0-0", "control": "coast"}, {"when": "****", "control": "brake"}]
    )
    assert control(rules, "-0-0") == "coast"
    assert control(rules, "0000") == "brake"
    for invalid in (
        rules[:-1],
        [None, rules[-1]],
        [{"when": "****", "control": "teleport"}],
    ):
        with pytest.raises(ValueError):
            check(invalid)


def test_frozen_flight_rules_reproduce_final_holdout_result():
    training = RESULTS / "training"
    data = json.loads((training / "refinement.json").read_text())
    policy = json.loads((training / "refined.json").read_text())
    assert evaluate(check(policy["rules"]), data["test_seeds"]) == data["refined"]


@pytest.mark.parametrize(
    "path", sorted((RESULTS / "live").glob("*.json")), ids=lambda p: p.stem
)
def test_live_flight_replays(path):
    trace = json.loads(path.read_text())
    assert trace["verdict"] == replay(trace)
