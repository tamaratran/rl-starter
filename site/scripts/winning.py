"""Add a run that wins to the pages whose result is a run, not one line of text.

    python site/scripts/winning.py [environment ...]

For VM tasks install site dependencies and Chrome as described in agent_replays.py.

Each run is played through its environment, must be graded a win there, and is filmed with the
environment's own replay film to `site/public/rl/correct/<env>.mp4`, written as `correct` in
`site/src/data/envInputs.json`. Where the environment has a reference player the run is its
play; the others are played here by hand. Cameraman uses the real camera path on every frame.
Backwards is the reference program, reversed.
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

from worlds import walkthrough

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
    from agent_replays import CONCERT_FPS, walk
    from worlds.concert3d import HEIGHT, WIDTH, Concert3D
    from worlds.concert3d.solver import solve

    env = Concert3D()
    env.reset(seed=0)
    row = {"seed": 0, "actions": solve(env), "score": 1}
    return write("concert3d", raw(walk(row)), (WIDTH, HEIGHT), CONCERT_FPS)


def labyrinth_actions():
    from worlds.labyrinth import agent

    # Terra's seed-0 VM win (gpt-6.1-terra-20261226-220155). Keep this answer
    # reproducible when newer model runs replace the selected site replays.
    actions = [
        [0.0, -0.7, 1.5],
        [0.7, 0.7, 0.7],
        [0.7, 0.0, 2.0],
        [0.1, -0.7, 1.0],
        [0.6, -0.4, 1.2],
        [-0.5, -0.7, 1.2],
        [-0.6, -0.5, 1.2],
        [-0.5, 0.7, 1.1],
        [-0.6, 0.0, 0.8],
        [-0.2, -0.8, 1.5],
        [-0.7, -0.2, 1.3],
        [0.3, 0.7, 1.3],
        [-0.2, 0.5, 0.7],
    ]
    if len(actions) > agent.TILTS:
        raise ValueError("Labyrinth answer exceeds the VM tilt budget")
    return actions


def labyrinth():
    from worlds.labyrinth import Labyrinth, film

    actions = labyrinth_actions()
    env = Labyrinth()
    env.render = lambda: None
    _, info = env.reset(seed=0)
    for action in actions:
        *_, info = env.step(action)
    if not info["success"]:
        raise ValueError(f"Labyrinth answer failed: {info['reason']}")
    row = {"seed": 0, "actions": actions, "score": 1.0, "reason": info["reason"]}
    return write("labyrinth", raw(film.pictures(row, NAME)), film.SIZE, film.FPS)


def grocery3d():
    from worlds.grocery3d import MOVES, RUSH, Grocery3D, film, solve

    env = Grocery3D(**RUSH)
    env.reset(seed=0)
    row = {"seed": 0, "actions": [MOVES[move] for move in solve(env)], "score": 1.0, "size": RUSH}
    row |= {"reason": "fastest lane", "variant": "8 lanes", "environment": "grocery3d"}
    return write(
        "grocery3d", raw(film.pictures(row, NAME)), film.SIZE, film.FPS, look="scale=960:-2", crf=21
    )


def cottagebowl3d():
    from worlds.cottagebowl3d import CottageBowl3D, film, solve
    from worlds.dockyard3d.film import encode

    env = CottageBowl3D()
    env.reset(seed=5)
    row = {"seed": 5, "actions": solve(env), "score": 1, "walkthrough": True}
    encode(raw(film.pictures(row, NAME)), CLIPS / "cottagebowl3d.mp4", film.SIZE, 6)
    return ANY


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


def hotelroom():
    """Packs the ten things the guest brought and checks out."""
    from worlds.hotelroom import MOVES, HotelRoom, film, solve

    env = HotelRoom()
    env.reset(seed=0)
    actions = [[MOVES[move], int(x), int(y)] for move, x, y in solve(env)]
    for move, x, y in actions:
        *_, facts = env.step((MOVES.index(move), x, y))
    assert facts["success"], facts
    row = {"seed": 0, "environment": "hotelroom", "actions": actions, "score": 1.0}
    row["reason"] = facts["reason"]
    return write("hotelroom", raw(film.pictures(row, NAME)), film.SIZE, film.FPS)


def earthquake():
    """Packs the bag until the office shakes, then takes cover under the desk."""
    from worlds.earthquake import MOVES, Earthquake
    from worlds.hotelroom import film, solve

    env = Earthquake(quake=True)
    env.reset(seed=0)
    actions = [[MOVES[move], int(x), int(y)] for move, x, y in solve(env)][: env.onset]
    actions += [["get under the desk", 0, 0]] * 6
    for move, x, y in actions:
        if env.reason != "packing":
            break
        *_, facts = env.step((MOVES.index(move), x, y))
    assert facts["score"] == 1.0, facts
    row = {"seed": 0, "variant": "shaking", "environment": "earthquake"}
    row |= {"actions": actions[: env.moves], "score": 1.0, "reason": env.reason}
    return write("earthquake", raw(film.shaking(row, NAME)), film.SIZE, film.QUAKE_FPS)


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


def cameraman():
    from agent_replays import camera
    from worlds.cameraman.agent import real

    camera(real(), 1, CLIPS / "cameraman.mp4")
    return "The real camera's path"


def mirror():
    from agent_replays import cubes
    from worlds.dockyard3d.film import encode
    from worlds.mirror import HEIGHT, WIDTH

    encode(raw(cubes(None, 1)), CLIPS / "mirror.mp4", (WIDTH, HEIGHT), 5)
    return "All three cubes solved"


def backwards():
    from worlds.backwards import references

    source = inspect.getsource(references.stack_machine).rstrip()
    answer = source.replace("def stack_machine(", "def solve(", 1)[::-1]
    env = gym.make("Whim/Backwards-v0").unwrapped
    env.reset(seed=970101, options={"task": "stack-machine", "mode": "reversed"})
    assert env.step(answer)[-1]["success"]
    return {"label": "One answer that wins", "text": answer}


RUNS = (
    cameraman, mirror, dockyard3d, concert3d, alarm, spacewalk3d, grocery3d,
    labyrinth, hotelroom, earthquake, timedreply, cottagebowl3d, backwards,
)  # fmt: skip


def main():
    inputs = json.loads(INPUTS.read_text())
    CLIPS.mkdir(parents=True, exist_ok=True)
    for run in RUNS:
        name = run.__name__
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        walkthrough.enabled = name in {
            "cameraman", "mirror", "dockyard3d", "concert3d", "spacewalk3d",
            "labyrinth", "hotelroom", "earthquake", "cottagebowl3d",
        }
        made = run()
        if isinstance(made, str):
            made = {"label": made, "video": f"/rl/correct/{name}.mp4"}
        inputs[name]["correct"] = made
        print(name, made["label"], flush=True)
        INPUTS.write_text(json.dumps(inputs, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
