import json

import pytest

from worlds.bench import replays
from worlds.bench.run import SEEDS


def row(seed, score, **more):
    return {
        "model": "openai:gpt-6-astra",
        "environment": "marble",
        "variant": "default",
        "options": {},
        "seed": seed,
        "score": score,
        "actions": [1],
    } | more


def test_the_first_seed_of_each_variant_gets_a_video_that_must_match_its_grade(
    tmp_path,
):
    rows = [row(SEEDS[0], 0.0), row(SEEDS[1], 1.0)]
    rows.append({"model": "openai:gpt-6-astra", "environment": "backwards", "seed": 0})
    (tmp_path / "openai-gpt-6-astra.jsonl").write_text("\n".join(map(json.dumps, rows)))
    twin = [row(SEEDS[0], 1.0, model="other:gpt-6-astra")]
    (tmp_path / "other-gpt-6-astra.jsonl").write_text(json.dumps(twin[0]))
    assert "(other-gpt-6-astra/" in replays.index(replays.collect(tmp_path)[1])
    (tmp_path / "other-gpt-6-astra.jsonl").unlink()
    jobs, table = replays.collect(tmp_path)
    assert len(jobs) == 1
    path, trace, _ = jobs[0]
    assert trace["policy"] == "GPT-6 Astra" and trace["seed"] == SEEDS[0]
    assert "[lost](openai-gpt-6-astra/marble-default.mp4)" in replays.index(table)
    assert 'src="openai-gpt-6-astra/marble-default.mp4"' in replays.gallery(table)

    assert replays.render(jobs[0]).stat().st_size > 1000
    kept = path.read_bytes()
    with pytest.raises(ValueError, match="disagreed"):
        replays.render((path, trace, 1.0))
    assert [each.name for each in path.parent.iterdir()] == [path.name]
    assert path.read_bytes() == kept
