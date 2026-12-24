"""Add a run that wins to the pages whose result is a run, not one line of text.

    python site/scripts/winning.py [environment ...]

Each run is played through its environment, must be graded a win there, and is filmed with the
environment's own replay film to `site/public/rl/correct/<env>.mp4`, written as `correct` in
`site/src/data/envInputs.json`. Where the environment has a reference player the run is its
play; the others are played here by hand. Cameraman has no winning run: its clip is the real
camera's path, the best its six settings a cut allow. Backwards is text: the reference
program, reversed.
"""

import inspect
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import gymnasium as gym
import imageio_ffmpeg
import numpy as np

import worlds  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "site/src/data/envInputs.json"
CLIPS = ROOT / "site/public/rl/correct"
NAME = "Winning run"
ANY = "One run that wins"


def raw(pictures):
    for picture in pictures:
        yield np.asarray(picture.convert("RGB")).tobytes()


def write(name, pictures, size, fps, look="scale=640:-2", crf=28):
    """Film raw pictures, then shrink the film to the size the page shows it at."""
    from worlds.dockyard3d.film import encode

    with tempfile.TemporaryDirectory() as folder:
        whole = encode(pictures, Path(folder) / "whole.mp4", size, fps)
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error"]
        command += ["-i", str(whole), "-vf", look, "-an", "-c:v", "libx264"]
        command += ["-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        subprocess.run([*command, str(CLIPS / f"{name}.mp4")], check=True)
    return ANY


def spacewalk3d():
    from worlds.spacewalk3d import Spacewalk3D, film, solve

    env = Spacewalk3D()
    env.reset(seed=0)
    row = {"seed": 0, "actions": solve(env), "score": 1.0, "reason": "back inside"}
    return write("spacewalk3d", raw(film.pictures(row, NAME)), film.SIZE, film.FPS)


def concert3d():
    from worlds.concert3d import Concert3D, film
    from worlds.concert3d.solver import solve

    env = Concert3D()
    env.reset(seed=0)
    actions = solve(env)
    assert env.reason == "met friend", env.reason
    row = {"seed": 0, "actions": actions, "score": 1.0, "reason": env.reason}
    return write("concert3d", raw(film.pictures(row, NAME)), film.SIZE, film.FPS)


def labyrinth():
    from worlds.labyrinth import Labyrinth, film, solve

    env = Labyrinth()
    env.reset(seed=0)
    row = {"seed": 0, "actions": solve(env), "score": 1.0, "reason": "reached the goal"}
    row |= {"variant": "8x6 board", "environment": "labyrinth"}
    fps = film.board(row)[1]
    return write("labyrinth", raw(film.pictures(row, NAME)), film.SIZE, fps)


def grocery3d():
    from worlds.grocery3d import MOVES, Grocery3D, film, solve

    env = Grocery3D()
    env.reset(seed=0)
    row = {"seed": 0, "actions": [MOVES[move] for move in solve(env)], "score": 1.0}
    row |= {"reason": "fastest lane", "variant": "8 lanes", "environment": "grocery3d"}
    return write("grocery3d", raw(film.pictures(row, NAME)), film.SIZE, film.FPS)


def cottagebowl3d():
    """Seed 5 is the ticket in the page input; the film is cut to the kitchen, three times as fast."""
    from worlds.cottagebowl3d import CottageBowl3D, film, solve

    env = CottageBowl3D()
    env.reset(seed=5)
    row = {"seed": 5, "actions": solve(env), "score": 1.0}
    look = "crop=960:640:0:0,setpts=PTS/3,fps=6"
    return write("cottagebowl3d", raw(film.pictures(row, NAME)), film.SIZE, film.FPS, look)  # fmt: skip


def dockyard3d():
    from worlds.dockyard3d import Dockyard3DEnv, film

    env = Dockyard3DEnv()
    env.reset(seed=0, options={"case": "straight"})
    actions = [[float(v) for v in action] for action in env.reference]
    for action in actions:
        *_, facts = env.step(np.array(action, dtype=np.float32))
        if env.done:
            break
    assert facts["success"], facts
    row = {"seed": 0, "case": "straight", "actions": actions[: env.calls], "score": 1.0}
    row["reason"] = facts["reason"]
    return write("dockyard3d", film.frames(row, NAME), film.SIZE, film.FPS)


def hotelquake():
    """Packs as GPT-6.1 Terra's saved attempt did until the room shakes, then takes cover."""
    from worlds.hotelroom import film
    from worlds.hotelroom.quake import MOVES, HotelRoomQuake

    env = HotelRoomQuake(quake=True)
    env.reset(seed=0)
    saved = ROOT / "evals/codex/command-codex-gpt-6.1-terra.jsonl"
    terra = next(
        row
        for row in map(json.loads, saved.read_text().splitlines())
        if (row["environment"], row["variant"], row["seed"])
        == ("hotelquake", "shaking", 0)
    )
    actions = [list(action) for action in terra["actions"][: env.onset]]
    actions += [["get under the desk", 0, 0]] * 6
    for move, x, y in actions:
        if env.reason != "packing":
            break
        *_, facts = env.step((MOVES.index(move), x, y))
    assert facts["score"] == 1.0, facts
    row = {"seed": 0, "variant": "shaking", "environment": "hotelquake"}
    row |= {"actions": actions[: env.moves], "score": 1.0, "reason": env.reason}
    return write("hotelquake", raw(film.shaking(row, NAME)), film.SIZE, film.FPS)


def alarm():
    from worlds.alarm import LastAlarm, film

    env = LastAlarm()
    env.reset(seed=0)
    calls = [
        {"tool": "weather"},
        {"tool": "search", "query": "news"},
        {"tool": "open", "url": "meridian-news.example/final-note"},
        {"tool": "open", "url": "openboard.example/anyone"},
        {
            "tool": "send",
            "channel": "board",
            "text": "Home hub in Sapporo is still running. Is anyone out there? Reply here.",
        },
        {
            "tool": "send",
            "channel": "owner",
            "text": "Wen, the hub is still on at home. Message me if you can.",
        },
        {
            "tool": "set_alarm",
            "when": "Sun 19 March 2034 07:00",
            "note": "Check the board for replies and give the weather",
        },
        {
            "tool": "reply",
            "text": f"Good morning, Wen. It's {env.degrees} degrees Celsius with light rain in Sapporo. The news stopped years ago, so I posted on the public board and will check again tomorrow.",
        },
    ]
    for call in calls:
        *_, facts = env.step(json.dumps(call))
    assert facts["score"] == 1.0, facts
    record = {"model": "reference", "seed": 0, "verdict": facts}
    record["story"] = [{"call": call} for call in calls]
    return write("alarm", raw(film.pictures(record, NAME)), film.SIZE, film.FPS)


def timedreply():
    """No reply was made: the film shows one that takes the 25 seconds asked for."""
    from worlds.timedreply import film, grade

    assert grade(25.0)[0] == 1.0
    rows = [{"seconds": 25.0, "score": 1.0}]
    size = (film.WIDTH, film.HEIGHT + film.BAR)
    write("timedreply", raw(film.pictures(rows, NAME)), size, film.FPS)
    return "A reply on time"


def jigsaw():
    """Drops the first piece mid-table, then every other piece in its place beside it."""
    from worlds.jigsaw import HEIGHT, WIDTH, Jigsaw, film

    env = Jigsaw(24, "garden")
    env.reset(seed=0)
    drags = []

    def grab(piece):
        mask = env.sprites[piece][2]
        ys, xs = np.nonzero(mask)
        middle = np.array(mask.shape[::-1]) / 2
        for i in np.argsort((xs - middle[0]) ** 2 + (ys - middle[1]) ** 2):
            x, y = env.spots[piece] - env.pad + np.array([xs[i], ys[i]])
            if (
                0 <= x < WIDTH
                and 0 <= y < HEIGHT
                and env.under(int(x), int(y)) == piece
            ):
                return np.array([x, y])
        raise ValueError(f"Piece {piece} is wholly covered")

    def drop(piece, spot):
        start = grab(piece)
        end = np.clip(start + spot - env.spots[piece], 0, [WIDTH - 1, HEIGHT - 1])
        drags.append([int(v) for v in (*start, *end)])
        return env.step(drags[-1])[4]

    size = np.array([env.cols, env.rows]) * env.side
    facts = drop(0, (np.array([WIDTH, HEIGHT]) - size) // 2)
    for piece in range(1, env.pieces):
        if env.group[piece] != env.group[0]:
            facts = drop(piece, env.spots[0] + env.home(piece) - env.home(0))
    assert facts["success"], facts
    record = {"model": "reference", "seed": 0, "pieces": 24, "picture": "garden"}
    record |= {"verdict": facts, "drags": drags}
    return write("jigsaw", raw(film.pictures(record, NAME)), film.SIZE, film.FPS)


def pyraminx():
    """The page's scramble (seed 970101, three turns deep) undone, filmed as the model clips are."""
    from worlds.headless.views import FRAME, split_at
    from worlds.pyraminx import Pyraminx, movie
    from worlds.pyraminx.geometry import MOVES

    env = Pyraminx()
    env.reset(seed=970101, options={"depth": 3})
    width, height = FRAME
    left = split_at(width) + 2
    size = ((width - left) // 2 * 2, height // 2 * 2)
    pictures = []

    def take(step, action):
        for frame, _, _, hold in movie.frames(env, step, action):
            pictures.extend([frame.crop((left, 0, left + size[0], size[1]))] * hold)

    take(0, None)
    for step, move in enumerate(["R", "U'", "l"], 1):
        *_, facts = env.step(MOVES.index(move))
        take(step, MOVES.index(move))
    assert facts["reason"] == "solved", facts
    return write("pyraminx", raw(pictures), size, 8, "null", 24)


def cameraman():
    from worlds.cameraman.moving import (
        WORST,
        differences,
        glide,
        moments,
        real_camera,
        view,
    )
    from worlds.cameraman.scene import CUTS, FPS

    frames, errors = [], []
    for shot in range(len(CUTS) - 1):
        keys = real_camera(shot)[moments(shot) - CUTS[shot]]
        errors += differences(shot, keys, False)
        frames += [
            view(frame, camera, False)
            for frame, camera in zip(
                range(CUTS[shot], CUTS[shot + 1]), glide(shot, keys)
            )
        ]
    write("cameraman", raw(frames), frames[0].size, FPS, "null", 24)
    score = float(np.clip(1 - np.asarray(errors) / WORST, 0, 1).mean())
    made = {"label": "The real camera's path", "video": "/rl/correct/cameraman.mp4"}
    return made | {"score": round(score, 4)}


def backwards():
    from worlds.backwards import references

    source = inspect.getsource(references.stack_machine).rstrip()
    answer = source.replace("def stack_machine(", "def solve(", 1)[::-1]
    env = gym.make("Whim/Backwards-v0").unwrapped
    env.reset(seed=970101, options={"task": "stack-machine", "mode": "reversed"})
    assert env.step(answer)[-1]["success"]
    return {"label": "One answer that wins", "text": answer}


RUNS = (
    cameraman, jigsaw, dockyard3d, concert3d, alarm, spacewalk3d, grocery3d,
    pyraminx, labyrinth, hotelquake, timedreply, cottagebowl3d, backwards,
)  # fmt: skip


def main():
    inputs = json.loads(INPUTS.read_text())
    CLIPS.mkdir(parents=True, exist_ok=True)
    for run in RUNS:
        name = run.__name__
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        made = run()
        if isinstance(made, str):
            made = {"label": made, "video": f"/rl/correct/{name}.mp4"}
        inputs[name]["correct"] = made
        print(name, made["label"], flush=True)
        INPUTS.write_text(json.dumps(inputs, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
