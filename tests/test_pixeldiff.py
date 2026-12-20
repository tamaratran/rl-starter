import gymnasium as gym
import pytest
from PIL import Image

import worlds  # noqa: F401
from worlds.pixeldiff import LIMIT, MATCH_THRESHOLD, PixelDiff, pixel_metrics, solve
from worlds.pixeldiff.film import film
from worlds.pixeldiff.layout import Node, _padding, apply_patch, parse_css, render_tree


def test_every_scene_starts_broken_and_solver_reaches_exact_match():
    seen = set()
    for seed in range(25):
        env = gym.make("Whim/PixelDiff-v0").unwrapped
        _, info = env.reset(seed=seed)
        seen.add(info["scene"])
        assert info["pixel_match"] < MATCH_THRESHOLD
        assert "bugs_remaining" not in info
        assert not info["success"]
        patches = solve(env)
        assert len(patches) <= LIMIT
        for patch in patches:
            _, reward, ended, truncated, info = env.step(patch)
        assert (reward, ended, truncated, info["success"]) == (1.0, True, False, True)
        assert info["pixel_match"] == 1.0
        assert info["bugs_remaining"] == 0
    assert seen == {"pricing", "modal", "dashboard", "checkout", "settings"}


def test_every_bug_in_every_scene_produces_visible_pixel_diff():
    import copy

    from worlds.pixeldiff.scenes import ACCENTS, BUILDERS, PANEL_SIZE

    for builder in BUILDERS:
        scene = builder(ACCENTS[0])
        target = render_tree(scene.root, scene.target_styles, PANEL_SIZE)
        for sel, prop, broken_val, target_val in scene.bug_pool:
            assert scene.target_styles[sel][prop] == target_val
            styles = copy.deepcopy(scene.target_styles)
            styles[sel][prop] = broken_val
            broken = render_tree(scene.root, styles, PANEL_SIZE)
            match, _ = pixel_metrics(target, broken)
            assert match < 1.0, f"{scene.name}: {sel} {prop}={broken_val} had no diff"


def test_one_shot_combined_patch_wins_on_first_step():
    env = PixelDiff()
    env.reset(seed=1)
    combined = "\n".join(solve(env))
    _, reward, ended, truncated, info = env.step(combined)
    assert (reward, ended, truncated, info["success"]) == (1.0, True, False, True)
    assert info["steps"] == 1


def test_invalid_css_is_ignored_and_episode_truncates_at_limit():
    env = PixelDiff()
    _, start = env.reset(seed=0)
    for step in range(1, LIMIT + 1):
        _, reward, ended, truncated, info = env.step("not valid css {{{")
        assert reward == 0.0 and not ended
        assert info["applied"] == 0
        assert info["pixel_match"] == start["pixel_match"]
        assert truncated == (step == LIMIT)
    with pytest.raises(RuntimeError):
        env.step(".page { gap: 1px; }")


def test_css_parser_strips_comments_and_ignores_unknown_properties():
    parsed = parse_css("/* fix */ .modal { z-index: 20; bogus-prop: 99px; }")
    assert parsed == {".modal": {"z-index": "20"}}
    updated, count = apply_patch(
        {".modal": {"z-index": "5"}}, ".modal { z-index: 20; }"
    )
    assert count == 1 and updated[".modal"]["z-index"] == "20"


def test_css_parser_edge_cases():
    assert parse_css(".featured .meta { text-align: center; }") == {}
    assert parse_css(".a, .b { gap: 8px; }") == {
        ".a": {"gap": "8px"},
        ".b": {"gap": "8px"},
    }
    assert parse_css(".modal { Z-INDEX: 20 !important; }") == {
        ".modal": {"z-index": "20"}
    }
    assert _padding("10px 20px 30px") == (10, 20, 30, 20)


def test_pixel_metrics_requires_exact_rgb_equality():
    a = Image.new("RGB", (10, 10), (100, 100, 100))
    b = Image.new("RGB", (10, 10), (101, 100, 100))
    match, mad = pixel_metrics(a, b)
    assert match == 0.0 and mad > 0.0


def test_nested_negative_z_index_stays_inside_parent_stacking_context():
    root = Node(
        "root",
        children=[
            Node("scrim"),
            Node("modal", children=[Node("child")]),
        ],
    )
    styles = {
        ".root": {"width": "40px", "height": "40px", "background": "#ffffff"},
        ".scrim": {
            "position": "absolute",
            "top": "0px",
            "left": "0px",
            "width": "40px",
            "height": "40px",
            "background": "#000000",
            "z-index": "10",
        },
        ".modal": {
            "position": "absolute",
            "top": "0px",
            "left": "0px",
            "width": "40px",
            "height": "40px",
            "background": "#ffffff",
            "z-index": "20",
        },
        ".child": {
            "position": "absolute",
            "top": "0px",
            "left": "0px",
            "width": "40px",
            "height": "40px",
            "background": "#ff0000",
            "z-index": "-1",
        },
    }
    img = render_tree(root, styles, (40, 40))
    assert img.getpixel((20, 20)) == (255, 0, 0)


def test_film_writes_mp4(tmp_path):
    out = film(tmp_path / "pixeldiff.mp4", seed=0)
    assert out.exists() and out.stat().st_size > 10_000


def test_row_reverse_aligns_flex_start_to_right_edge():
    from worlds.pixeldiff.layout import Node

    root = Node("row", children=(Node("a"), Node("b")))
    styles = {
        ".row": {
            "display": "flex",
            "flex-direction": "row-reverse",
            "justify-content": "flex-start",
            "width": "100px",
            "height": "20px",
            "background": "#ffffff",
        },
        ".a": {"width": "20px", "height": "20px", "background": "#ff0000"},
        ".b": {"width": "20px", "height": "20px", "background": "#0000ff"},
    }
    img = render_tree(root, styles, (100, 20))
    assert img.getpixel((10, 10)) == (255, 255, 255)
    assert img.getpixel((70, 10)) == (0, 0, 255)
    assert img.getpixel((90, 10)) == (255, 0, 0)


def test_solver_stops_when_canceling_bugs_already_match():
    env = PixelDiff()
    env.reset(seed=326)
    # Apply the last 4 planted fixes first so only 1 chunk is needed to win
    pre_patch = "\n".join(
        f"{sel} {{ {prop}: {target_val}; }}"
        for sel, prop, _, target_val in env.planted[2:]
    )
    env.step(pre_patch)
    patches = solve(env)
    assert len(patches) == 1
    for patch in patches:
        _, reward, ended, truncated, info = env.step(patch)
    assert (reward, ended, truncated, info["success"]) == (1.0, True, False, True)
