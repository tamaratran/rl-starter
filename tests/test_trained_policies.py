"""A local checkpoint should drive the same RGB policy as a bundled checkpoint."""

import json
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("PIL")
pytest.importorskip("shapely")

from worlds.headless import SCENARIOS, collect, replay
from worlds.train_policies import TRAINERS, checkpoint


@pytest.mark.parametrize("name", TRAINERS)
def test_frozen_and_initial_parameters_on_each_task(name):
    model = TRAINERS[name]
    for options in model.OPTIONS:
        seed = SCENARIOS[name].seed
        before = collect(name, seed, untrained=True, options=options)
        local = collect(name, seed, parameters=model.initial(), options=options)
        assert before["actions"] == local["actions"]
        weights = checkpoint(name)
        assert not weights.flags.writeable
        after = collect(name, seed, parameters=weights.copy(), options=options)
        assert after == collect(name, seed, options=options)
        assert replay(after)["score"] == 1


@pytest.mark.parametrize("name", ["shop", "marble"])
def test_image_adapter_exposes_rgb_at_reset_and_step(name):
    model = TRAINERS[name]
    with model.image_env() as env:
        options = model.OPTIONS[0]
        frame, _ = env.reset(seed=1, options=options)
        assert frame.shape[-1] == 3 and env.observation_space.contains(frame)
        action = model.choose(
            checkpoint(name), frame, options, np.random.default_rng(1)
        )
        assert env.action_space.contains(action)
        frame, _, _, _, _ = env.step(action)
        assert env.observation_space.contains(frame)


def test_cli_plays_the_requested_local_checkpoint(tmp_path):
    path = tmp_path / "local.npy"
    np.save(path, TRAINERS["shop"].initial())
    output = tmp_path / "run"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "worlds.headless",
            "--env",
            "shop",
            "--weights",
            str(path),
            "--output",
            str(output),
            "--no-video",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    trace = json.loads((output / "shop.json").read_text())
    assert trace["actions"] == collect("shop", untrained=True)["actions"]
    assert trace["verdict"] == replay(trace)
