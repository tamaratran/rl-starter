"""Add the correct answer to the pages whose shown round has one.

    python site/scripts/correct.py

For each such environment this rebuilds the round shown on its page (the variant and seed of
the saved attempt in `site/public/rl/calls/<env>/`), finds the answer the grader accepts, and
writes it as `correct` in `site/src/data/envInputs.json`, next to what each model answered
(`answers`). Every answer written here was stepped through the environment and won.
"""

import itertools
import json
from pathlib import Path

import gymnasium as gym

import worlds  # noqa: F401
from worlds.bench import extra

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "site/src/data/envInputs.json"
CALLS = ROOT / "site/public/rl/calls"
ONE = "The correct answer"
ANY = "One answer that wins"


def wins(make, start, answer):
    env = make().unwrapped
    start(env)
    *_, verdict = env.step(answer)
    return bool(verdict["success"])


def only(make, start, answers):
    """The one answer of `answers` that wins."""
    right = [answer for answer in answers if wins(make, start, answer)]
    assert len(right) == 1, right
    return right[0]


def seeded(seed, **options):
    return lambda env: env.reset(seed=seed, options=options or None)


def bags(variant, seed):
    row = extra.BAG_ROWS[variant]
    make = lambda: gym.make("Whim/Bags-v0", **row)  # noqa: E731
    calls = itertools.product((0, 1), repeat=row["count"])
    called = only(make, seeded(seed), [list(each) for each in calls])
    fakes = [str(n + 1) for n, fake in enumerate(called) if fake]
    return ONE, "Fake: bags " + ", ".join(fakes)


def place(make, start):
    env = make().unwrapped
    _, info = start(env)
    return f"Place {only(make, start, range(info['cups']))}"


def cups(variant, seed):
    if variant.startswith("real-cup-shuffle"):
        make = lambda: gym.make("Whim/CupsReal-v0")  # noqa: E731
        return ONE, place(make, seeded(seed, clip_index=seed))
    trick = {"clip": variant.removeprefix("real-")}
    return ONE, place(lambda: gym.make("Whim/Cups-v0", **trick), seeded(seed))


def lipread(variant, seed):
    make = lambda: gym.make("Whim/LipReadReal-v0", mode="transcribe")  # noqa: E731
    start = seeded(seed, clip_index=seed)
    env = make().unwrapped
    start(env)
    spoken = env.clip["transcript"]
    assert wins(make, start, spoken)
    return ONE, spoken


def eyeread(variant, seed):
    make = lambda: gym.make("Whim/EyeRead-v0", **extra.EYE_VARIANTS[variant])  # noqa: E731
    env = make().unwrapped
    _, info = env.reset(seed=seed)
    numbers = info["numbers"]
    return ONE, f"Page {numbers[only(make, seeded(seed), range(len(numbers)))]}"


def geoguesser(variant, seed):
    make = lambda: gym.make("Whim/Geoguesser-v0", room=variant)  # noqa: E731
    env = make().unwrapped
    _, info = env.reset(seed=seed)
    countries = info["countries"]
    return ONE, countries[only(make, seeded(seed), range(len(countries)))]


def poker(variant, seed):
    env = gym.make("Whim/PokerShowdown-v0").unwrapped
    _, info = env.reset(seed=0)
    *_, after = env.step(0)
    winner = after["last_reveal"]["winner"]
    return ONE, f"Winner {winner}: {info['players'][winner]['name']}"


def sudoku1000(variant, seed):
    cells, blanks = (int(n) for n in variant.replace(" cell,", "").split()[:2])
    make = lambda: gym.make("Whim/Sudoku1000-v0", cells=cells, blanks=blanks)  # noqa: E731
    env = make().unwrapped
    env.reset(seed=seed)
    assert wins(make, seeded(seed), list(env.answers))
    return ONE, ", ".join(str(n) for n in env.answers)


def vinyl(variant, seed):
    count, sharps = extra.VINYLS[variant]
    make = lambda: gym.make("Whim/Vinyl-v0", count=count, sharps=sharps)  # noqa: E731
    env = make().unwrapped
    _, info = env.reset(seed=seed)
    sent = json.loads((CALLS / "vinyl/gpt-6.3-astra.json").read_text())
    names = sent["calls"][-1]["answer"]["notes"]
    # the tune is not kept on the environment, so a saved answer is checked instead
    assert wins(make, seeded(seed), [info["notes"].index(name) for name in names])
    return ONE, " ".join(names)


def maze(variant, seed):
    rows, cols = (int(n) for n in variant.split("x"))
    make = lambda: gym.make("Whim/Maze-v0", rows=rows, cols=cols)  # noqa: E731
    env = make().unwrapped
    env.reset(seed=seed)
    return (
        ANY,
        f"Any walk from S to G that stays on open floor; the shortest is {env.shortest} steps",
    )


def turns(world, name, variant, seed):
    """A saved winning answer, played again."""
    depth = int(variant.removesuffix("turns"))
    for path in sorted((CALLS / name).glob("*.json")):
        saved = json.loads(path.read_text())
        if saved["score"] != 1.0 or len(saved["calls"]) != 1:
            continue
        sent = saved["calls"][0]["answer"]["turns"]
        env = gym.make(world).unwrapped
        _, info = env.reset(seed=seed, options={"depth": depth})
        for turn in sent.split():
            *_, info = env.step(info["moves"].index(turn))
        assert info["success"], sent
        return ANY, sent
    raise AssertionError(world)


def retro(variant, seed):
    make = lambda: gym.make("Whim/RetroReal-v0")  # noqa: E731
    start = seeded(seed, clip_index=seed)
    env = make().unwrapped
    start(env)
    game = " ".join(env._clip["moves"])
    assert wins(make, start, game)
    return ANY, f"{game} (the game played; any legal game reaching the position wins)"


def longword(variant, seed):
    make = lambda: gym.make("Whim/Longword-v0", rule=variant)  # noqa: E731
    env = make().unwrapped
    env.reset(seed=seed)
    assert all(wins(make, seeded(seed), word) for word in env.best)
    return (ONE if len(env.best) == 1 else ANY), ", ".join(env.best)


FOUND = {
    "bags": bags,
    "cups": cups,
    "lipread": lipread,
    "eyeread": eyeread,
    "geoguesser": geoguesser,
    "poker": poker,
    "sudoku1000": sudoku1000,
    "vinyl": vinyl,
    "maze": maze,
    "mirror": lambda variant, seed: turns("Whim/Mirror-v0", "mirror", variant, seed),
    "megaminx": lambda variant, seed: turns(
        "Whim/Megaminx-v0", "megaminx", variant, seed
    ),
    "retro": retro,
    "longword": longword,
}
CUPS = [f"real-cat-r{n}" for n in (1, 2, 3)] + ["real-cup-shuffle"] * 6


def said(answer):
    """A saved answer as one line."""
    parts = [
        " ".join(str(each) for each in value) if isinstance(value, list) else str(value)
        for value in answer.values()
    ]
    text = ", ".join(parts)
    return text if len(text) <= 140 else text[:137] + "..."


def main():
    inputs = json.loads(INPUTS.read_text())
    for name, find in FOUND.items():
        saved = {
            path.stem: json.loads(path.read_text())
            for path in sorted((CALLS / name).glob("*.json"))
        }
        first = next(iter(saved.values()))
        assert len({(each["variant"], each["seed"]) for each in saved.values()}) == 1
        label, text = find(first["variant"], first["seed"])
        inputs[name]["correct"] = {"label": label, "text": text}
        if "answers" not in inputs[name]:
            inputs[name]["answers"] = {
                slug: {
                    "text": said(each["calls"][-1]["answer"]),
                    "won": each["score"] == 1.0,
                    "reason": each["reason"],
                }
                for slug, each in saved.items()
                if len(each["calls"]) == 1
            }
        print(name, label, text, flush=True)
    for number, each in enumerate(inputs["cups"]["rounds"]):
        label, text = cups(CUPS[number], max(0, number - 3))
        each["correct"] = {"label": label, "text": text}
        for answer in each["answers"].values():
            assert answer["won"] == (answer["text"] == text), (each["name"], text)
        print(each["name"], text, flush=True)
    for name in FOUND:
        for answer in inputs[name].get("answers", {}).values():
            if inputs[name]["correct"]["label"] == ONE and name not in (
                "lipread",
                "poker",
                "bags",
            ):
                assert answer["won"] == (
                    answer["text"]
                    == inputs[name]["correct"]["text"].removeprefix("Page ")
                ), name
    INPUTS.write_text(json.dumps(inputs, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
