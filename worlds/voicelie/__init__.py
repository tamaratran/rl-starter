"""Catch the caller who changed their story: pair recordings by voice, then compare them."""

from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from ..fonts import sans

RATE = 16000
LONGEST = 5 * RATE  # no call with its silences and the gap after it lasts longer
VARIANTS = {
    "4-callers-distinct": {"callers": 4, "voices": "distinct", "line": "clean"},
    "6-callers-mixed": {"callers": 6, "voices": "mixed", "line": "phone"},
    "6-callers-alike": {"callers": 6, "voices": "alike", "line": "bad"},
}
# Each place: saying outright that you were there, then two ways of implying it.
PLACES = {
    "kitchen": (
        "I was in the kitchen when the lights went out.",
        "I had just put the kettle on the stove.",
        "I was washing up the dinner plates at the sink.",
    ),
    "library": (
        "I was in the library when the lights went out.",
        "I was pulling a book down from the top shelf.",
        "I was reading in the armchair by the bookcases.",
    ),
    "garden": (
        "I was in the garden when the lights went out.",
        "I was out watering the rose beds.",
        "I was sitting on the bench under the apple tree.",
    ),
    "cellar": (
        "I was in the cellar when the lights went out.",
        "I was choosing a bottle from the wine racks downstairs.",
        "I was down by the barrels fetching more wine.",
    ),
    "ballroom": (
        "I was in the ballroom when the lights went out.",
        "I was dancing right under the big chandelier.",
        "I was standing by the band while they played a waltz.",
    ),
    "garage": (
        "I was in the garage when the lights went out.",
        "I was looking under the bonnet of the old car.",
        "I was putting the bicycles away next to the cars.",
    ),
    "attic": (
        "I was in the attic when the lights went out.",
        "I was up under the roof going through old trunks.",
        "I was up the ladder in among the rafters.",
    ),
    "pool": (
        "I was by the swimming pool when the lights went out.",
        "I was swimming lengths and had to feel for the steps.",
        "I was drying off on a lounger beside the water.",
    ),
}
SENTENCES = [each for said in PLACES.values() for each in said]
# The speakers of the voice model, by pitch: six lower voices, then six higher ones.
VOICES = (7, 261, 369, 34, 338, 152, 2, 13, 574, 4, 109, 408)
FAR = (0, 5, 7, 11)
LINES = {"clean": (0.0, 0.004), "phone": (1.0, 0.012), "bad": (1.0, 0.03)}
RULES = (
    "A necklace went missing from a house party during a power cut. Afterwards every guest "
    "phoned the police tip line twice, a day apart, and each time said in one sentence where "
    "they were when the lights went out, or what they were doing, which places them in one "
    "of these: {places}. Several guests may have been in the same place. The calls are "
    "anonymous and in no particular order, so only the voice tells you which two calls came "
    "from the same guest. Every guest but one told the same story twice. One guest's two "
    "calls put them in two different places. Name that guest's two recordings."
)


@lru_cache
def bank():
    """Every voice saying every sentence: a list of sample arrays for each voice."""
    with np.load(Path(__file__).with_name("voices.npz")) as saved:
        coded, ends = saved["coded"], saved["ends"]
    # The clips are stored with eight-bit mu-law companding, as telephone audio is.
    level = coded.astype(np.float32) / 127.5 - 1
    audio = np.sign(level) * ((1 + 255.0) ** np.abs(level) - 1) / 255.0
    clips = np.split(audio, ends[:-1])
    count = len(SENTENCES)
    return [clips[n * count : (n + 1) * count] for n in range(len(VOICES))]


def room(sentence):
    return next(place for place, said in PLACES.items() if sentence in said)


def suspects(statements):
    """Every pair of calls that could be the liar's, going by the words alone."""
    rooms = [room(each) for each in statements]

    def pairs_up(left):
        """Whether these calls can all be paired as one guest's two different sentences."""
        for place in PLACES:
            said = [statements[n] for n in left if rooms[n] == place]
            most = max((said.count(each) for each in said), default=0)
            if len(said) % 2 or most > len(said) // 2:
                return False
        return True

    found = []
    for one in range(len(statements)):
        for other in range(one + 1, len(statements)):
            rest = [n for n in range(len(statements)) if n not in (one, other)]
            if rooms[one] != rooms[other] and pairs_up(rest):
                found.append((one, other))
    return found


def cast(rng, callers, voices):
    """Who rang: each guest's voice and two sentences, the liar's from two places."""
    if voices == "alike":
        low = int(rng.integers(2)) * 6
        pool = list(range(low, low + 6))
    elif voices == "distinct":
        # Voices far apart in pitch come first, so no two guests sound close.
        pool = [
            *rng.permutation(FAR),
            *rng.permutation(sorted(set(range(12)) - set(FAR))),
        ]
        pool = pool[:callers]
    else:
        pool = list(range(12))
    while True:
        speaking = [int(v) for v in rng.permutation(pool)[:callers]]
        there, lie = (str(p) for p in rng.choice(list(PLACES), 2, replace=False))
        # At least one honest guest was in each of the liar's two places.
        others = [there, lie]
        spare = [str(p) for p in rng.choice(list(PLACES), callers - 3)]
        others += [str(rng.choice([there, lie, each, each])) for each in spare]
        guests = [(str(rng.choice(PLACES[there])), str(rng.choice(PLACES[lie])))]
        for place in rng.permutation(others):
            pair = rng.permutation(3)[:2]
            guests.append(tuple(PLACES[str(place)][int(n)] for n in pair))
        order = rng.permutation(2 * callers)
        calls = [(guest, call) for guest in range(callers) for call in range(2)]
        calls = [calls[int(n)] for n in order]
        statements = [guests[guest][call] for guest, call in calls]
        # The words alone must leave plenty of pairs open.
        if len(suspects(statements)) >= 2 * callers:
            return speaking, calls, statements


def telephone(rng, clip, line):
    """One call as the tip line recorded it: its own level, line and hiss."""
    narrow, hiss = LINES[line]
    padded = np.concatenate(
        [np.zeros(int(rng.uniform(0.15, 0.35) * RATE), np.float32), clip]
    )
    padded = np.concatenate(
        [padded, np.zeros(int(rng.uniform(0.15, 0.35) * RATE), np.float32)]
    )
    spectrum = np.fft.rfft(padded)
    hertz = np.fft.rfftfreq(len(padded), 1 / RATE)
    if narrow:
        low, high = rng.uniform(250, 380), rng.uniform(3000, 3500)
        passed = 1 / np.sqrt(1 + (low / np.maximum(hertz, 1)) ** 6)
        passed = passed / np.sqrt(1 + (hertz / high) ** 10)
        spectrum = spectrum * passed
    # Each handset colours the voice a little differently.
    tilt = rng.uniform(-3, 3) * np.log2(np.maximum(hertz, 100) / 1000)
    spectrum = spectrum * 10 ** (tilt / 20)
    heard = np.fft.irfft(spectrum, len(padded))
    heard = heard / max(np.abs(heard).max(), 1e-6) * rng.uniform(0.45, 0.9)
    noise = rng.normal(0, hiss * rng.uniform(0.6, 1.4), len(heard))
    if line == "bad":
        hum = np.sin(2 * np.pi * rng.choice([50, 60]) * np.arange(len(heard)) / RATE)
        noise = noise + hum * rng.uniform(0.004, 0.012)
    return np.clip(heard + noise, -1, 1).astype(np.float32)


def spectrogram(audio, tall=384):
    """A call up to 4 kHz with fine enough pitch lines to see a voice's harmonics."""
    size, hop = 1024, 64
    padded = np.pad(audio, (size // 2, size // 2))
    starts = np.arange(0, len(padded) - size, hop)
    frames = padded[starts[:, None] + np.arange(size)] * np.hanning(size)
    power = np.abs(np.fft.rfft(frames, axis=1))[:, : size // 4] ** 2
    level = 10 * np.log10(power + 1e-9)
    level = np.clip((level - level.max() + 70) / 70, 0, 1).T[::-1]
    # Dark to bright through purple and orange.
    stops = np.array(
        [(6, 6, 20), (70, 20, 110), (180, 55, 100), (245, 140, 50), (252, 245, 190)]
    )
    place = level * (len(stops) - 1)
    lower = np.clip(place.astype(int), 0, len(stops) - 2)
    mix = (place - lower)[..., None]
    picture = stops[lower] * (1 - mix) + stops[lower + 1] * mix
    image = Image.fromarray(picture.astype(np.uint8))
    return image.resize((image.width, tall), Image.Resampling.BILINEAR)


def page(audio, number):
    """A call's spectrogram with its number, a time ruler and a frequency scale."""
    graph = spectrogram(audio)
    left, top, foot = 44, 26, 20
    sheet = Image.new(
        "RGB", (left + graph.width + 8, top + graph.height + foot), "white"
    )
    sheet.paste(graph, (left, top))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (left, top // 2), f"Recording {number}", "black", sans(15, True), anchor="lm"
    )
    for khz in range(5):
        y = top + graph.height * (1 - khz / 4)
        draw.text((left - 5, y), f"{khz}k", "black", sans(11), anchor="rm")
    for half in range(int(len(audio) / RATE * 2) + 1):
        x = left + half * RATE // 2 // 64
        draw.line([(x, top + graph.height), (x, top + graph.height + 4)], "black")
        draw.text(
            (x, top + graph.height + 12),
            f"{half / 2:g}s",
            "black",
            sans(11),
            anchor="mm",
        )
    return np.asarray(sheet)


class VoiceLie(gym.Env):
    """Hear every call once, then name the two calls made by the guest who lied."""

    metadata: ClassVar = {"render_modes": []}

    def __init__(self, render_mode=None, callers=6, voices="mixed", line="phone"):
        if not 3 <= callers <= 6 or voices not in ("distinct", "mixed", "alike"):
            raise ValueError("Use 3 to 6 callers with distinct, mixed or alike voices")
        if line not in LINES:
            raise ValueError(f"Use a line from {', '.join(LINES)}")
        self.callers, self.voices, self.line = callers, voices, line
        self.observation_space = spaces.Box(-1, 1, (2 * callers * LONGEST,), np.float32)
        self.action_space = spaces.MultiDiscrete([2 * callers, 2 * callers])
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.speaking, self.calls, self.statements = cast(
            rng, self.callers, self.voices
        )
        clips = bank()
        self.audio = [
            telephone(
                rng, clips[self.speaking[guest]][SENTENCES.index(said)], self.line
            )
            for (guest, _), said in zip(self.calls, self.statements)
        ]
        self.liar = tuple(n for n, (guest, _) in enumerate(self.calls) if guest == 0)
        self.verdict = None
        gap = np.zeros(RATE // 2, np.float32)
        track, spans = [], []
        for each in self.audio:
            start = sum(len(part) for part in track)
            spans.append((start, start + len(each)))
            track += [each, gap]
        heard = np.concatenate(track[:-1])
        # The track is padded with silence to one length; info["samples"] is how much is calls.
        self.track = np.zeros(self.observation_space.shape, np.float32)
        self.track[: len(heard)] = heard
        info = {
            "statement": RULES.format(places=", ".join(PLACES)),
            "statements": list(self.statements),
            "recordings": list(self.audio),
            "spans": spans,
            "samples": len(heard),
            "rate": RATE,
        }
        return self.track, info

    def pages(self):
        """Every call as a labelled spectrogram, numbered from 1."""
        return [page(each, n) for n, each in enumerate(self.audio, 1)]

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("The guest has already been named")
        try:
            named = list(action)
        except TypeError:
            raise ValueError("Name two recordings") from None
        whole = all(
            isinstance(n, (int, np.integer)) and type(n) is not bool for n in named
        )
        if len(named) != 2 or not whole:
            raise ValueError("Name two recordings")
        if not all(0 <= n < 2 * self.callers for n in named):
            raise ValueError(f"Name recordings from 0 to {2 * self.callers - 1}")
        named = tuple(sorted(int(n) for n in named))
        success = named == self.liar
        if success:
            reason = "named the guest who changed their story"
        elif named[0] == named[1]:
            reason = "named one recording twice"
        elif self.calls[named[0]][0] == self.calls[named[1]][0]:
            reason = "named a guest who told the same story twice"
        else:
            reason = "named calls from two different guests"
        self.verdict = {
            "success": success,
            "reason": reason,
            "picked": [n + 1 for n in named],
            "liar": [n + 1 for n in self.liar],
            "guests": [guest for guest, _ in self.calls],
        }
        return self.track, float(success), True, False, self.verdict


def replay(seed, action, **settings):
    """Grade a saved answer on the same calls."""
    env = VoiceLie(**settings)
    env.reset(seed=seed)
    return env.step(action)[-1]
