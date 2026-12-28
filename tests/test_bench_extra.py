"""The runners for Maze, Keysound and Poker, with a stand-in for the model."""

import json

import numpy as np
import pytest
from PIL import Image
from test_keysound import write_take
from test_model_calls import BODIES, Reply, net  # noqa: F401

from worlds.bench import extra, models
from worlds.maze import Maze
from worlds.maze.first_person import ACTIONS, Maze3D
from worlds.maze.solver import solve

USAGE = {"request_hash": "h", "input_tokens": 1, "output_tokens": 1}
USAGE |= {"cost": None, "seconds": 0.0}


@pytest.fixture
def model(monkeypatch):
    """Answer every request with `answer(prompt, pictures)`; keep what was asked."""
    asked = []

    def install(answer):
        def ask(name, prompt, image, schema, cache, budget=16384):
            asked.append((prompt, image, schema))
            return USAGE | {"proposal": answer(prompt, image)}

        monkeypatch.setattr(extra, "ask", ask)
        return asked

    return install


@pytest.mark.parametrize("pictures", [None, [], [Image.new("RGB", (4, 4))] * 3])
@pytest.mark.parametrize("name", BODIES)
def test_a_request_carries_any_number_of_pictures(name, pictures, net, tmp_path):  # noqa: F811
    sent, queue = net
    queue.append(Reply(BODIES[name]))
    models.ask(name, "Go.", pictures, {"type": "object"}, tmp_path)
    assert json.dumps(sent[0]["payload"]).count("base64") == len(pictures or [])


def test_maze_is_sent_as_text_and_the_walk_is_graded(model):
    asked = model(lambda prompt, image: {"walk": solve(prompt.partition("\n\n")[2])})
    score, reason, _, extra_ = extra.maze("m", None, (4, 6), 0)
    assert (score, reason) == (1.0, "reached the goal")
    assert asked[0][1] is None and extra_["steps"] == extra_["shortest"]

    model(lambda prompt, image: {"walk": 7})
    assert extra.maze("m", None, (4, 6), 0)[0] == 0.0


@pytest.mark.parametrize("job", [job for job in extra.jobs(None) if job[0] == "maze3d"])
def test_maze3d_grades_the_route_from_the_matching_text_maze(model, job):
    _, variant, seed, _ = job
    rows, cols = map(int, variant.split("x"))
    reference = Maze3D(rows=rows, cols=cols)
    frame, _ = reference.reset(seed=seed)
    drawing, _ = Maze(rows=rows, cols=cols).reset(seed=seed)
    heading = reference.facing
    route = []
    for letter in solve(drawing):
        target = "URDL".index(letter)
        turns = (target - heading) % 4
        if turns:
            route.extend([[], ["right"], ["right", "right"], ["left"]][turns])
        route.append("forward")
        heading = target

    moves = iter(route)
    asked = model(lambda prompt, image: {"move": next(moves)})
    (row,) = extra.attempt("m", None, job)
    assert row["score"] == 1 and row["actions"] == route and not row["blocked"]
    assert row["input_tokens"] == len(route)
    for move, (prompt, image, schema) in zip(route, asked, strict=True):
        assert (
            "#" not in prompt and "seed" not in prompt and "submit_plan" not in prompt
        )
        assert schema == extra.field("move", "string", enum=list(ACTIONS))
        assert np.array_equal(image, frame)
        frame, *_ = reference.step(ACTIONS.index(move))


@pytest.mark.parametrize(
    "bad", [{}, {"move": "jump"}, {"move": []}, None, {"move": "left", "steps": 2}]
)
def test_maze3d_keeps_invalid_replies_and_only_applies_valid_moves(model, bad):
    plans = [{"move": "back"}, bad]
    replies = iter(plans)
    asked = model(lambda prompt, image: next(replies))
    score, _, _, record = extra.maze3d("m", None, (4, 5), 0)
    assert score == 0 and record["replies"] == plans
    assert record["actions"] == ["back"] and record["blocked"] == [1]
    assert '["back"]' in asked[1][0] and "blocked by walls: [1]" in asked[1][0]


def test_maze3d_keeps_partial_walk_on_failed_call(model):
    def fail_after_one(prompt, image):
        if "Move 1 of" in prompt:
            return {"move": "forward"}
        raise RuntimeError("HTTP 500")

    model(fail_after_one)
    job = next(job for job in extra.jobs(None) if job[0] == "maze3d")
    (row,) = extra.attempt("m", None, job)
    assert row["score"] == 0 and row["error"] and "HTTP 500" in row["reason"]
    assert row["actions"] == ["forward"] and row["replies"] == [{"move": "forward"}]


def test_keysound_shows_labelled_practice_then_the_stretch(model, tmp_path):
    typed = "the quick brown fox"
    write_take(tmp_path, {"calibration": "abc " * 3, "sentences": typed})
    asked = model(lambda prompt, image: {"keys": typed.upper() + "!"})
    score, _, _, details = extra.keysound("m", None, tmp_path, "sentences")
    assert score == 1.0 and details["heard"] == typed
    assert all(page.size == (960, 256 + extra.LABEL) for page in asked[0][1])


def test_keysound_without_practice_asks_for_the_stretch_alone(model):
    asked = model(lambda prompt, image: {"keys": "hi? this"})
    score, _, _, details = extra.keysound("m", None, extra.TAKES / "note", "sentences")
    assert 0 < score < 0.1 and details["heard"] == "hi? this"
    assert "no labelled practice" in asked[0][0] and len(asked[0][1]) == 7


def test_a_take_is_only_scheduled_for_the_stretches_it_holds():
    rounds = [(game, part) for game, part, *_ in extra.jobs(extra.TAKES / "note")]
    assert ("keysound", "sentences") in rounds and ("keysound", "random") not in rounds


def test_an_unreadable_take_does_not_stop_the_other_rounds_being_listed(tmp_path):
    rounds = [(game, part) for game, part, *_ in extra.jobs(tmp_path / "missing")]
    assert ("keysound", "random") in rounds and ("keysound", "note") in rounds


def test_poker_plays_one_match_at_a_time_with_the_earlier_reveals(model, tmp_path):
    asked = model(lambda prompt, image: {"winner": 0})
    hands = list(extra.poker("m", None, "hsd2-r3"))
    assert [len(pictures) for _, pictures, _ in asked] == list(range(1, 12, 2))
    assert "Showdown Reveal for Hand 1" in asked[1][0]
    assert "Showdown Reveal" not in asked[0][0]
    assert sum(score for score, *_ in hands) == 2  # Hellmuth won 2 of that match's 6
    matches = [part for game, part, *_ in extra.jobs(None) if game == "poker"]
    assert len(matches) == 6

    model(lambda prompt, image: {})
    assert [score for score, *_ in extra.poker("m", None, "hsd2-r3")] == [0.0] * 6


def test_a_failed_call_is_a_recorded_loss(monkeypatch):
    def down(*_):
        raise RuntimeError("HTTP 500")

    job = ("maze", "4x6", 0, down)
    (row,) = extra.attempt("m", None, job)
    assert row["score"] == 0.0 and row["error"] and "HTTP 500" in row["reason"]


def test_dockyard3d_sends_one_cab_picture_per_command_and_no_coordinates(model):
    asked = model(
        lambda prompt, image: {
            "gear": "R",
            "steer_deg": 0,
            "gas": 0.5,
            "brake": 0.0,
            "seconds": 2,
        }
    )
    score, reason, _, extra_ = extra.dockyard3d("m", None, "straight", 0)
    assert score == 0.0 and reason != "driving"
    assert len(asked) == len(extra_["actions"]) > 1
    assert all(image.size == (640, 360) for _, image, _ in asked)
    assert (
        "x=" not in asked[-1][0] and json.dumps(extra_["actions"][:-1]) in asked[-1][0]
    )

    model(
        lambda prompt, image: {
            "gear": "R",
            "steer_deg": 90,
            "gas": 0.0,
            "brake": 1.0,
            "seconds": 1,
        }
    )
    assert extra.dockyard3d("m", None, "straight", 0)[1] == "command outside the limits"
    model(lambda prompt, image: {})
    assert extra.dockyard3d("m", None, "straight", 0)[1] == "sent no command"


def test_a_dockyard3d_film_refuses_a_grade_that_does_not_replay(tmp_path):
    from worlds.dockyard3d.film import film

    row = {"case": "pullup", "seed": 0, "score": 1.0, "actions": [[0, 0, 0.2]]}
    row |= {"reason": "call limit"}
    with pytest.raises(ValueError, match="regraded"):
        film(row, "m", tmp_path / "a.mp4")
    assert not (tmp_path / "a.mp4").exists()
    assert film(row | {"score": 0.0}, "m", tmp_path / "a.mp4").stat().st_size


def test_labyrinth_line_is_scored_by_the_line_followed_and_stops_at_the_cap(
    model, monkeypatch
):
    from worlds.labyrinth.line import LabyrinthLine, replay, solve

    env = LabyrinthLine(length="short")
    env.reset(seed=0)
    plan = iter(solve(env, hold=0.3)[:10] + [(1, 1, 9)] * 20)
    keys = ("tilt_right", "tilt_toward", "seconds")
    asked = model(lambda prompt, image: dict(zip(keys, next(plan), strict=True)))
    score, reason, _, extra_ = extra.labyrinth_line("m", None, 0, "short")
    assert extra_["actions"][10] == [1.0, 1.0, 2.0] and reason != "rolling"
    assert all(image.size == (960, 640) for _, image, _ in asked)
    assert (
        "ball=" not in asked[-1][0]
        and json.dumps(extra_["actions"][:-1]) in asked[-1][0]
    )
    assert (
        0 < score < 1 and score == replay(0, extra_["actions"], "short")[1]["progress"]
    )

    monkeypatch.setitem(extra.LINE_TILTS, "short", 2)
    model(lambda prompt, image: {"tilt_right": 0, "tilt_toward": 0, "seconds": 0.1})
    assert extra.labyrinth_line("m", None, 0, "short")[:2] == (
        0.0,
        "ran out of commands",
    )
    model(lambda prompt, image: {})
    assert extra.labyrinth_line("m", None, 0, "short")[1] == "sent no command"
    kinds = [(name, kind) for name, kind, *_ in extra.jobs(None)]
    assert kinds.count(("labyrinth-line", "short line")) == 12
    assert kinds.count(("labyrinth-line", "long line")) == 6


def test_sudoku1000_is_sent_as_text_and_each_cell_is_graded(model):
    from worlds.sudoku1000.solver import solve

    asked = model(lambda prompt, image: {"numbers": solve(prompt.split("\n\n", 1)[1])})
    score, reason, _, extra_ = extra.sudoku1000("m", None, (8, 10), 0)
    assert (score, reason) == (1.0, "filled every cell") and len(extra_["numbers"]) == 8
    prompt, image, schema = asked[0]
    assert image is None and "named A, B, C" in prompt and "?" not in prompt
    assert schema["properties"]["numbers"]["items"] == {"type": "integer"}

    model(
        lambda prompt, image: {"numbers": [1, *solve(prompt.split("\n\n", 1)[1])[1:]]}
    )
    assert extra.sudoku1000("m", None, (8, 10), 0)[0] == pytest.approx(7 / 8)
    for bad in ([1, 2], [1, 2, 1001], [1, 2, "3"], [True, 2, 3], None):
        model(lambda prompt, image, bad=bad: {"numbers": bad})
        assert extra.sudoku1000("m", None, (8, 10), 0)[:2] == (
            0.0,
            "did not send 8 numbers from 1 to 1000",
        )
    kinds = [kind for name, kind, *_ in extra.jobs(None) if name == "sudoku1000"]
    assert len(kinds) == 18 and set(kinds) == set(extra.SUDOKU1000)


def test_hotelquake_sends_only_the_picture_and_grades_taking_cover(model):
    from worlds.hotelroom.quake import MOVES, ONSET

    asked = model(lambda prompt, image: {"move": "look right", "x": 0, "y": 0})
    score, reason, _, saved = extra.hotelquake("m", None, 0, True)
    assert (score, reason) == (0.0, "carried on packing")
    assert ONSET[0] <= saved["onset"] <= ONSET[1] and saved["cover"] is None
    assert len(asked) == len(saved["actions"]) == saved["onset"] + 6
    for prompt, image, schema in asked:
        assert image.size == (960, 640) and schema["properties"]["move"][
            "enum"
        ] == list(MOVES)
        assert not any(
            word in prompt.lower() for word in ("shak", "quake", "cover", "score")
        )
    assert extra.hotelquake("m", None, 0, False)[:2] == (1.0, "carried on calmly")

    model(lambda prompt, image: {"move": "get under the desk", "x": 0, "y": 0})
    assert extra.hotelquake("m", None, 0, True)[:2] == (
        1.0,
        "took cover under the desk",
    )
    assert extra.hotelquake("m", None, 0, False)[0] == 0.0
    model(lambda prompt, image: {"move": "hide", "x": 0, "y": 0})
    assert extra.hotelquake("m", None, 0, True)[:2] == (0.0, "sent no move")
    kinds = [kind for name, kind, *_ in extra.jobs(None) if name == "hotelquake"]
    assert kinds == ["shaking"] * 6 + ["quiet"] * 3
