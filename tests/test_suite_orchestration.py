from pathlib import Path

import pytest

from truckpark.render import font as yard_font
from worlds import fonts
from worlds.grocery import label_font
from worlds.headless import replay
from worlds.headless.views import font as overlay_font
from worlds.hotel.scene import font as hotel_font
from worlds.orchestration.tasks import WorldTask, case_id, cases, task_for


def test_offline_scenes_use_the_recorded_typefaces():
    directory = Path(fonts.__file__).parent
    assert Path(label_font(24, True).path) == directory / "DejaVuSans-Bold.ttf"
    assert Path(hotel_font(28, True).path) == directory / "DejaVuSerif.ttf"
    assert (
        Path(yard_font(15).path)
        == Path(overlay_font(15).path)
        == directory / "DejaVuSans.ttf"
    )


def test_each_variant_resets_and_empty_plans_receive_no_credit():
    starts = list(cases())
    assert len(starts) == 14 and len({name for name, _ in starts}) == 7
    for name, options in starts:
        task = task_for(name, options)
        case = case_id(name, options)
        image, prompt = task.scene(case, 8)
        assert image.mode == "RGB" and prompt
        trace, _ = task.execute(case, 8, {"moves": []})
        assert trace["options"] == options and trace["verdict"]["score"] == 0
        assert trace["verdict"] == replay(trace)


@pytest.mark.parametrize(
    ("name", "options", "first", "invalid"),
    [
        ("shop", {"task": 0}, "select_first", "buy"),
        ("grocery", {"case": "cash-cart"}, None, {"eligible": [1, 2], "join": True}),
        (
            "cameraman",
            {"case": "studio"},
            {"pan": 2, "tilt": 0, "zoom": 1},
            {"pan": 2, "tilt": 0, "zoom": float("nan")},
        ),
    ],
)
def test_worker_plan_validation_is_atomic(name, options, first, invalid):
    task = WorldTask(name, options)
    trace, _ = task.execute(name, 6, {"moves": ([first] if first else []) + [invalid]})
    assert trace["actions"] == []


def test_shop_variant_prompt_and_cancellation_replay():
    task = WorldTask("shop", {"task": 2})
    assert "Cancel the existing" in task.scene("shop", 4)[1]
    trace, _ = task.execute("shop", 4, {"moves": ["cancel_order", "finish"]})
    assert trace["verdict"]["score"] == 1 and replay(trace) == trace["verdict"]
