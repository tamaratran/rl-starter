"""Read an animal's lips: a silent clip of it saying one sentence, and a list to pick from."""

from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from ..fonts import sans
from . import mouth
from .mouth import ANIMALS, SIZE

FPS = 12
VARIANTS = {
    "4-different": {"choices": 4, "alike": 0, "restless": False},
    "8-similar": {"choices": 8, "alike": 2, "restless": False},
    "12-one-word": {"choices": 12, "alike": 3, "restless": True},
    "12-mumbled": {"choices": 12, "alike": 3, "restless": True, "mumble": True},
    "12-look-alike-clear": {"choices": 12, "alike": 3, "restless": True, "close": True},
    "12-look-alike": {
        "choices": 12,
        "alike": 3,
        "restless": True,
        "close": True,
        "mumble": True,
    },
}
# A sentence takes one phrase from each list, in this order.
PHRASES = (
    (
        "the farmer", "my mother", "that fox", "the vet", "your brother", "the postman",
        "a small boy", "the old goose", "the baker", "my uncle", "the white hen",
        "a fat pigeon", "the children", "our teacher",
    ),
    (
        "stole", "hid", "ate", "found", "dropped", "chewed", "buried", "licked", "moved",
        "broke", "washed", "took", "sold", "kicked",
    ),
    (
        "my blanket", "the carrots", "your sandwich", "the red ball", "five apples",
        "the gate key", "a wet sock", "the water bowl", "my dinner", "the yellow boots",
        "four pumpkins", "the garden hose", "a jar of honey", "the last biscuit",
    ),
    (
        "behind the barn", "under the sofa", "before breakfast", "in the garden",
        "by the river", "on thursday", "after the rain", "near the pond", "at midnight",
        "inside the shed", "over the fence", "this morning", "beside the tractor",
        "during the storm",
    ),
)  # fmt: skip
# Look-alike phrases for each place in the sentence: the same lips but for a shape or two.
CLOSE = (
    (
        "the baker", "the banker", "the barber", "the painter", "the pilot", "the miller",
        "the porter", "the butler", "the mayor", "the boxer", "the potter", "the piper",
        "the member", "the miner", "the mother", "the builder", "the banner", "the butcher",
        "the bather", "the biker",
    ),
    (
        "packed", "picked", "poked", "parked", "patched", "pushed", "passed", "missed",
        "boiled", "bought", "mopped", "mapped", "bumped", "moved", "paved", "baked",
        "biked", "booked", "peeled", "pulled", "mailed", "mended", "painted", "posted",
        "burned",
    ),
    (
        "the boots", "the beans", "the bats", "the pots", "the buns", "the bowls",
        "the books", "the bags", "the maps", "the mops", "the pies", "the bells",
        "the balls", "the pears", "the pipes", "the moths", "the bulbs",
    ),
    (
        "near the pond", "near the barn", "near the bench", "near the bank",
        "near the bins", "near the path", "near the bush", "near the mill", "near the pool",
        "near the pier", "near the bay", "near the beach", "near the boats",
        "near the bikes", "near the pub", "near the mall", "near the bar", "near the birch",
        "near the bog", "near the marsh", "near the moor", "near the park", "near the port",
    ),
)  # fmt: skip
# Sounds that look alike on the lips share a shape; the chart shows one picture for each.
SHAPES = {
    "p b m": {"open": 0.0, "round": -0.1},
    "f v": {"open": 0.12, "lift": 1.0, "bite": 0.35},
    "th": {"open": 0.24, "tongue": 1.0},
    "t d n s z": {"open": 0.2, "round": -0.35, "bite": 0.9, "lift": 0.3},
    "l": {"open": 0.34, "tongue": 0.8},
    "sh ch j": {"open": 0.26, "round": 0.55, "bite": 0.6},
    "k g ng h y": {"open": 0.33},
    "r": {"open": 0.26, "round": 0.6},
    "w oo": {"open": 0.2, "round": 1.0},
    "ee i": {"open": 0.3, "round": -0.55, "lift": 0.35},
    "e a": {"open": 0.68, "round": -0.25},
    "uh er": {"open": 0.5, "round": 0.15},
    "ah": {"open": 1.0},
    "aw oh": {"open": 0.72, "round": 0.65},
}
SOUNDS = {
    "p b m": "P B M",
    "f v": "F V",
    "th": "TH DH",
    "t d n s z": "T D N S Z",
    "l": "L",
    "sh ch j": "SH ZH CH JH",
    "k g ng h y": "K G NG HH Y",
    "r": "R",
    "w oo": "W UW UH",
    "ee i": "IY IH",
    "e a": "EH AE",
    "uh er": "AH ER",
    "ah": "AA",
    "aw oh": "AO",
}
LOOK = {sound: shape for shape, sounds in SOUNDS.items() for sound in sounds.split()}
GLIDES = {"AY": "AA IY", "AW": "AA UW", "OW": "AO UW", "OY": "AO IY", "EY": "EH IY"}
RULES = (
    "Someone filmed an animal talking, on a phone, with no sound. It says one sentence once, "
    "at an ordinary speaking pace, starting and ending with its mouth shut. Its mouth takes "
    "one shape for each sound of each word, running into the next as speech does; sounds "
    "that look alike share a shape, so p, b and m cannot be told apart, nor can f and v. "
    "The chart shows this animal making every shape, each labelled with its sounds. "
    "The jaw only ever slides sideways when the animal is chewing, which is not speech. "
    "Pick the sentence it said from the list."
)
MUMBLE = (
    " This animal mumbles: its jaw drops about half as far as the chart shows, "
    "while its lips still lift, purse and spread as they do there."
)
ALIKE = " The sentences on the list look much alike on the lips."


@lru_cache
def lexicon():
    lines = Path(__file__).with_name("words.txt").read_text().splitlines()
    return {
        word: tuple(said.split()) for word, said in (l.split(" ", 1) for l in lines)
    }


def shapes(sentence):
    """The mouth shapes of a sentence in order, each with whether its vowel is stressed."""
    seen = []
    for word in sentence.split():
        for sound in lexicon()[word]:
            name, stress = sound.rstrip("012"), sound[-1] == "1"
            for part in GLIDES.get(name, name).split():
                seen.append((LOOK[part], stress, name[0] in "AEIOU", len(seen) == 0))
        seen.append((None, False, False, False))  # the word ends
    return seen


def looks(sentence):
    """Only what the lips show: the shapes, with a repeated shape seen once."""
    row = [shape for shape, *_ in shapes(sentence) if shape]
    return tuple(a for a, b in zip(row, [None, *row]) if a != b)


def apart(one, other):
    """How many shapes must change to turn one sentence's lips into the other's."""
    one, other = looks(one), looks(other)
    row = list(range(len(other) + 1))
    for i, a in enumerate(one, 1):
        last, row[0] = row[0], i
        for j, b in enumerate(other, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (a != b))
    return row[-1]


def candidates(rng, choices, alike, close=False):
    """Sentences that share ``alike`` of their four phrases, and which one is said.

    The list is built first and the said sentence drawn from it afterwards, so nothing about
    the list (such as which sentence most resembles the rest) points to the answer.
    With ``close`` the phrases that differ are look-alikes, a shape or two apart.
    """
    bank = CLOSE if close else PHRASES

    def words(pick):
        return " ".join(
            (bank if slot in loose else PHRASES)[slot][n] for slot, n in enumerate(pick)
        )

    while True:
        base = [int(rng.integers(len(group))) for group in PHRASES]
        loose = sorted(rng.permutation(4)[: 4 - alike].tolist())
        # Each loose slot gets a few phrases; the list is drawn from their combinations.
        each = int(np.ceil(choices ** (1 / len(loose)))) if alike else len(PHRASES[0])
        pools = {
            slot: rng.permutation(len(bank[slot]))[:each].tolist() for slot in loose
        }
        grid = [[]]
        for slot in loose:
            grid = [[*row, option] for row in grid for option in pools[slot]]
        if len(grid) < choices:
            continue
        picks = []
        for row in rng.permutation(len(grid))[:choices]:
            pick = list(base)
            for slot, option in zip(loose, grid[row]):
                pick[slot] = option
            picks.append(words(pick))
        # Two sentences on the list always differ by lips that can be seen.
        if all(
            apart(one, other) >= (1 if close else 3)
            for n, one in enumerate(picks)
            for other in picks[:n]
        ):
            return picks, int(rng.integers(choices))


def smooth(rng, count, size, slow):
    """A wandering value: noise with everything faster than ``slow`` frames taken out."""
    noise = rng.normal(0, 1, count + 2 * slow)
    window = np.hanning(2 * slow + 1)
    wander = np.convolve(noise, window / window.sum(), mode="valid")[:count]
    return size * wander / max(np.std(wander), 1e-6)


def perform(rng, sentence, restless, mumble=False):
    """The mouth's shape in every frame of the clip, and when each word was said."""
    pace = float(rng.uniform(0.9, 1.2)) * (0.9 if restless else 1.0)
    wide = float(rng.uniform(0.8, 1.0))  # how far this animal opens its mouth
    if mumble:
        wide *= 0.5
    keys = [(0.0, mouth.REST)]  # a time and the shape the mouth has reached by then
    now = float(rng.uniform(0.3, 0.5))

    def chew(now):
        side = float(rng.choice([-1, 1]))
        for _ in range(int(rng.integers(2, 4))):
            beat = float(rng.uniform(0.3, 0.4))
            keys.append((now, mouth.REST))
            keys.append((now + 0.4 * beat, {"open": 0.4, "slide": 0.9 * side}))
            keys.append((now + 0.8 * beat, {"open": 0.05, "slide": -0.5 * side}))
            now += beat
        keys.append((now, mouth.REST))
        return now + float(rng.uniform(0.2, 0.35))

    if restless and rng.random() < 0.7:
        now = chew(now)
    keys.append((now - 0.08, mouth.REST))
    words, start = [], now
    pause = int(rng.integers(1, 4)) if rng.random() < (0.8 if restless else 0.4) else 0
    gaps = 0
    for shape, stress, vowel, _ in shapes(sentence):
        if shape is None:
            words.append((start, now))
            gaps += 1
            if gaps == pause:  # a breath between two words, mouth nearly shut
                rest = float(rng.uniform(0.3, 0.5))
                keys.append((now + 0.1, {"open": 0.06}))
                keys.append((now + rest - 0.08, {"open": 0.04}))
                now += rest
            else:
                now += float(rng.uniform(0.01, 0.05))
            start = now
            continue
        if vowel:
            long = rng.uniform(0.12, 0.17) if stress else rng.uniform(0.07, 0.1)
        else:
            long = rng.uniform(0.06, 0.09)
        long = float(long) * pace
        target = dict(SHAPES[shape])
        scale = (
            wide * float(rng.uniform(0.85, 1.1)) * (1.0 if stress or not vowel else 0.8)
        )
        target["open"] = target["open"] * scale
        # The mouth reaches a shape a third of the way in and holds it for another third.
        keys.append((now + 0.33 * long, target))
        keys.append((now + 0.67 * long, target))
        now += long
    keys.append((now + 0.1, mouth.REST))
    if restless and rng.random() < 0.7:
        now = chew(now + 0.3)
    end = now + float(rng.uniform(0.3, 0.5))
    keys.append((end, mouth.REST))
    times = np.array([when for when, _ in keys])
    names = ("open", "round", "lift", "tongue", "bite", "slide")
    tracks = {
        name: np.array([shape.get(name, 0.0) for _, shape in keys]) for name in names
    }
    count = int(np.ceil(end * FPS))
    frames = []
    for index in range(count):
        # The shutter is open for most of a frame, so quick movements blur together.
        open_for = (index + np.linspace(0.1, 0.9, 5)) / FPS
        frames.append(
            {n: float(np.interp(open_for, times, tracks[n]).mean()) for n in names}
        )
    return frames, words


def shoot(rng, animal, sentence, restless, mumble=False):
    """Every frame of the clip, the mouth's shape in each, and when each word was said."""
    moves, words = perform(rng, sentence, restless, mumble)
    count = len(moves)
    sway = 7.0 if restless else 3.0
    drift = np.stack([smooth(rng, count, sway, 14) for _ in range(2)], axis=1)
    roll = smooth(rng, count, np.radians(1.2 if restless else 0.5), 16)
    zoom = 1 + smooth(rng, count, 0.02 if restless else 0.008, 18)
    gain = 1 + smooth(rng, count, 0.02, 10)
    grain = np.random.default_rng(int(rng.integers(1 << 30)))
    frames = [
        mouth.frame(animal, move, (*drift[n], roll[n], zoom[n]), gain[n], grain)
        for n, move in enumerate(moves)
    ]
    return np.stack(frames), moves, words


@lru_cache
def chart(animal):
    """This animal making each mouth shape, labelled with the sounds that share it."""
    names = ["rest", *SHAPES]
    across, cell, label = 5, 200, 26
    down = -(-len(names) // across)
    sheet = Image.new("RGB", (across * cell, down * (cell + label)), (24, 26, 28))
    draw = ImageDraw.Draw(sheet)
    line = np.array(ANIMALS[animal]["line"])
    middle = (line[0] + line[-1]) / 2
    half = (line[-1, 0] - line[0, 0]) * 1.35
    for n, name in enumerate(names):
        shape = SHAPES.get(name, mouth.REST)
        picture = Image.fromarray(
            mouth.speak(animal, shape).clip(0, 255).astype(np.uint8)
        )
        top = min(middle[1] - half * 0.9, picture.height - 2 * half)
        box = (middle[0] - half, top, middle[0] + half, top + 2 * half)
        tile = picture.crop(tuple(int(v) for v in box)).resize(
            (cell, cell), Image.Resampling.LANCZOS
        )
        left, top = (n % across) * cell, (n // across) * (cell + label)
        sheet.paste(tile, (left, top + label))
        text = "mouth shut" if name == "rest" else name
        draw.text(
            (left + cell // 2, top + label // 2),
            text,
            (236, 232, 220),
            sans(15, True),
            anchor="mm",
        )
    return np.asarray(sheet)


class LipRead(gym.Env):
    """Watch the whole silent clip, then name the sentence the animal said."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": FPS}

    def __init__(
        self,
        render_mode=None,
        choices=8,
        alike=2,
        restless=False,
        animal=None,
        close=False,
        mumble=False,
    ):
        if not 2 <= choices <= 16 or alike not in range(4):
            raise ValueError(
                "Use 2 to 16 sentences that share 0 to 3 of their four phrases"
            )
        most = min(len(group) for group in (CLOSE if close else PHRASES))
        if alike == 3 and choices > most:
            # Only one phrase varies, so the list cannot be longer than its options.
            raise ValueError(f"Sentences that share 3 phrases come {most} at most")
        if animal is not None and animal not in ANIMALS:
            raise ValueError(f"Use one of {', '.join(ANIMALS)}")
        self.render_mode = render_mode
        self.choices, self.alike, self.restless, self.animal = (
            choices,
            alike,
            restless,
            animal,
        )
        self.near, self.mumble = bool(close), bool(mumble)
        self.observation_space = spaces.Sequence(
            spaces.Box(0, 255, (SIZE, SIZE, 3), np.uint8), stack=True
        )
        self.action_space = spaces.Discrete(choices)
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.speaker = self.animal or str(rng.choice(list(ANIMALS)))
        self.sentences, self.said = candidates(rng, self.choices, self.alike, self.near)
        self.video, self.moves, self.words = shoot(
            rng, self.speaker, self.sentences[self.said], self.restless, self.mumble
        )
        self.verdict = None
        info = {
            "statement": RULES
            + (MUMBLE if self.mumble else "")
            + (ALIKE if self.near else ""),
            "animal": self.speaker,
            "sentences": list(self.sentences),
            "chart": chart(self.speaker),
            "frames": len(self.video),
            "fps": FPS,
        }
        return self.video, info

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("The sentence has already been named")
        if isinstance(action, (bool, float)) or not self.action_space.contains(action):
            raise ValueError(f"Name a sentence from 0 to {self.choices - 1}")
        success = int(action) == self.said
        self.verdict = {
            "success": success,
            "reason": "named the sentence" if success else "named another sentence",
            "picked": self.sentences[int(action)],
            "said": self.sentences[self.said],
        }
        return self.video, float(success), True, False, self.verdict

    def render(self):
        return self.video[-1]


def replay(seed, candidate, **settings):
    """Grade a saved answer on a fresh clip."""
    env = LipRead(**settings)
    env.reset(seed=seed)
    return env.step(candidate)[-1]
