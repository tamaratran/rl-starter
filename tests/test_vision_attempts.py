"""Regrade the committed live-agent attempts offline, including the losses."""

import json
from pathlib import Path

import pytest

pytest.importorskip("PIL")
pytest.importorskip("shapely")

from worlds.headless import SCENARIOS, replay

ATTEMPTS = Path(__file__).resolve().parents[1] / "evals" / "vision"
# Recorded before these environments' rules changed; kept as history (evals/vision/README.md).
EARLIER_RULES = {"spacewalk", "hotel", "grocery", "shop", "marble"}


@pytest.mark.parametrize("name", sorted(set(SCENARIOS) - EARLIER_RULES))
def test_recorded_agent_attempt(name):
    trace = json.loads((ATTEMPTS / f"{name}.json").read_text())
    assert trace["environment"] == name and trace["actions"]
    assert trace["verdict"] == replay(trace)
