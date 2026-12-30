"""Render the submitted VM actions and rebuild scores from evals/agent-site.jsonl.

Run from the repository root with site dependencies installed and Chrome available:

    PYTHONPATH=. python site/scripts/agent_replays.py

Pass environment IDs to render a subset. Use the same PYTHONPATH for winning.py.
Each clip shows the same round across models. Scores cover all rounds.
"""

import json
import math
import sys
from importlib import import_module
from pathlib import Path
from statistics import mean

from PIL import Image

from worlds import walkthrough
from worlds.dockyard3d.film import encode

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "site/public/rl"
RUNS = ROOT / "site/src/data/envRuns.json"
CONCERT_FPS = 15


def check(actual, expected):
    if not math.isclose(actual, expected):
        raise ValueError(f"Replay scored {actual}, expected {expected}")


def camera(frames, saved, path):
    from worlds.cameraman import agent

    check(agent.score(frames)[0], saved)
    images = (agent.view(i, settings, replay=True) for i, settings in enumerate(frames))
    size = agent.view(0, frames[0], replay=True).size
    encode((image.tobytes() for image in images), path, size, agent.FPS)


def cubes(plans, saved):
    from worlds.headless.views import chip
    from worlds.mirror import NAMES, agent

    solved = 0
    for number, (cube, image) in enumerate(agent.mixed(), 1):
        label = f"Cube {number}"
        chip(image, 6, 5, label, size=17)
        yield from [image] * 5
        moves = cube.reference() if plans is None else [NAMES.index(t) for t in plans[number - 1]]
        for move in moves:
            image = Image.fromarray(cube.step(move)[0])
            chip(image, 6, 5, f"{label}  {NAMES[move]}", size=17)
            yield image
        solved += cube.solved()
        yield from [image] * 6
    check(solved / len(agent.DEPTHS), saved)


def walk(row):
    """Use the continuous crowd simulation without the old prompt/reply overlay."""
    from worlds.concert3d import Concert3D
    from worlds.concert3d.scene import draw

    hall = Concert3D()
    frame, info = hall.reset(seed=row["seed"])
    yield from [Image.fromarray(frame)] * 10
    rendered = 0
    for command in row["actions"]:
        trace = []
        frame, _, _, _, info = hall.step(command, trace)
        # The trace contains only turns and strides. A collision can consume
        # an entire command, moving someone aside without a single stride.
        trace.append(hall.state())
        for state in trace:
            end = round(state["clock"] * CONCERT_FPS)
            while rendered < end:
                rendered += 1
                clock = rendered / CONCERT_FPS
                yield draw(dict(state, clock=clock, left=max(hall.remaining - clock, 0)))
    check(info["success"], row["score"])
    yield from [Image.fromarray(frame)] * 15


def inputs(env, number):
    """Capture the same opening observation as the VM before its first action."""
    if env == "cameraman":  # The input is the original reference movie.
        return
    if env == "mirror":
        from worlds.mirror.agent import mixed

        pictures = [image for _, image in mixed()]
    else:
        if env == "earthquake":
            from worlds.earthquake import Earthquake
            from worlds.earthquake.agent import ROUNDS

            seed, quake = ROUNDS[number]
            frame, _ = Earthquake(quake=quake).reset(seed=seed)
        elif env == "hotelroom":
            from worlds.hotelroom import HotelRoom
            from worlds.hotelroom.agent import ROUNDS

            frame, _ = HotelRoom().reset(seed=ROUNDS[number])
        elif env == "dockyard3d":
            from worlds.dockyard3d.agent import start

            frame = start(number).render()
        elif env == "cottagebowl3d":
            from worlds.cottagebowl3d.agent import kitchen

            _, frame, _ = kitchen(number, observe=True)
        else:
            from worlds.concert3d import Concert3D
            from worlds.labyrinth import Labyrinth
            from worlds.spacewalk3d import Spacewalk3D

            world = {"concert3d": Concert3D, "labyrinth": Labyrinth, "spacewalk3d": Spacewalk3D}[env]
            frame, _ = world().reset(seed=number)
        pictures = [Image.fromarray(frame)]
    for index, image in enumerate(pictures):
        image.convert("RGB").save(PUBLIC / "inputs" / env / f"{index:02}.jpg", quality=94)


def film_run(row, name, path):
    env = row["env"]
    answer = row["replay"]
    walkthrough.enabled = row.get("renderer") == "walkthrough"
    if env == "cameraman":
        camera(answer["frames"], row["score"], path)
        return
    if env == "mirror":
        from worlds.mirror import HEIGHT, WIDTH

        pictures = cubes(answer["cubes"], row["score"])
        encode((p.tobytes() for p in pictures), path, (WIDTH, HEIGHT), 5)
        return

    module = "hotelroom" if env == "earthquake" else env
    film = import_module(f"worlds.{module}.film")
    seed = row["round"]
    if env == "dockyard3d":
        from worlds.dockyard3d.agent import ROUNDS

        case, seed = ROUNDS[row["round"]]
        if row["case"] != case:
            raise ValueError("The saved drive and replay use different yards")
    elif env == "hotelroom":
        from worlds.hotelroom.agent import ROUNDS

        seed = ROUNDS[row["round"]]
    elif env == "earthquake":
        from worlds.earthquake.agent import ROUNDS

        seed, shakes = ROUNDS[row["round"]]
        if not shakes:
            raise ValueError("Select a shaking room for this replay")
    row = dict(row, seed=seed, environment=env, walkthrough=walkthrough.enabled)
    row["actions"] = answer.get("commands", answer.get("moves"))
    if env == "dockyard3d":
        encode(film.frames(row, name), path, film.SIZE, film.FPS)
        return
    if env == "concert3d":
        encode((p.tobytes() for p in walk(row)), path, (film.WIDTH, film.HEIGHT), CONCERT_FPS)
        return
    if env == "alarm":
        row["story"] = [{"call": call} for call in answer["calls"]]
        check(row["verdict"]["score"], row["score"])
    if env == "grocery3d":
        from worlds.grocery3d import agent

        check(agent.grade(json.dumps(answer))["score"], row["score"])
        row["actions"] = answer["shops"][0]
        row["reason"] = row["shops"][0]
        row["score"] = float(row["reason"] == "fastest lane")
    if env == "earthquake":
        row["variant"] = "shaking"
        pictures = film.shaking(row, name)
    else:
        pictures = film.pictures(row, name)
    fps = 6 if env == "cottagebowl3d" else film.QUAKE_FPS if env == "earthquake" else film.FPS
    encode((p.convert("RGB").tobytes() for p in pictures), path, film.SIZE, fps)


def update_scores(runs, rows, environments):
    for env in environments:
        for model in runs["models"]:
            slug = model["slug"]
            attempts = [r for r in rows if r["env"] == env and r["model"] == slug]
            (clip,) = [r for r in attempts if "replay" in r]
            scores = [r["score"] for r in attempts]
            if env == "mirror":
                scores = [int(end == "solved") for end in clip["cubes"]]
            elif env == "grocery3d":
                scores = [int(end == "fastest lane") for end in clip["shops"]]
            video = f"/rl/models/{env}/{slug}.mp4"
            result = {"score": round(mean(scores), 4), "attempts": len(scores), "video": video}
            # Cameraman grades continuous similarity without a win threshold.
            if env != "cameraman":
                result["won"] = clip["score"] == 1
                result["wins"] = scores.count(1)
            runs["environments"][env][slug] = result


def main():
    runs = json.loads(RUNS.read_text())
    rows = list(map(json.loads, (ROOT / "evals/agent-site.jsonl").read_text().splitlines()))
    specs = json.loads((ROOT / "site/src/data/envSpecs.json").read_text())
    environments = {name for name, spec in specs.items() if spec.get("agent")}
    if sys.argv[1:]:
        environments.intersection_update(sys.argv[1:])
    names = {model["slug"]: model["name"] for model in runs["models"]}
    examples = {}
    for row in rows:
        if row["env"] not in environments or "replay" not in row:
            continue
        env = row["env"]
        if row.get("renderer") == "walkthrough":
            if env not in examples:
                walkthrough.enabled = True
                inputs(env, row["round"])
                examples[env] = row["round"]
            elif examples[env] != row["round"]:
                raise ValueError(f"Different replay rounds for {env}")
        slug = row["model"]
        path = PUBLIC / "models" / row["env"] / f"{slug}.mp4"
        print(path, flush=True)
        film_run(row, names[slug], path)
    update_scores(runs, rows, environments)
    RUNS.write_text(json.dumps(runs, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
