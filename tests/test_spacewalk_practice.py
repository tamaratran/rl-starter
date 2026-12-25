import pytest

pytest.importorskip("PIL")
pytest.importorskip("shapely")

from worlds.spacewalk import Spacewalk
from worlds.spacewalk.policy_search import check, control, layouts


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
