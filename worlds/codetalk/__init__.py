"""Codetalk: invent a language in a minute that a partner follows and a listener-in does not."""

import re
import time
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from worlds.fonts import sans

WIDTH, HEIGHT = 900, 420
CHARSET = "".join(chr(code) for code in range(32, 127)) + "\n"
SEATS = ("inventor", "speaker", "partner", "eavesdropper")
CARDS = {
    "inventor": ("Invent a language", "{limit:g} s to write it down for your partner"),
    "speaker": ("Say it in your language", "{count} messages, one per line"),
    "partner": ("What do they mean?", "you hold the inventor's note"),
    "eavesdropper": ("What do they mean?", "you know only {known} of the {count}"),
    "over": ("Round over", "{reason}"),
}
NAMES = [
    "ada",
    "boris",
    "carmen",
    "dmitri",
    "elena",
    "farid",
    "greta",
    "hugo",
    "ingrid",
    "jonas",
]
VERBS = ["bring", "paint", "wrap", "borrow", "polish", "fold", "water", "juggle"]
THINGS = [
    "teapot",
    "kite",
    "accordion",
    "cactus",
    "umbrella",
    "pancake",
    "lantern",
    "bicycle",
    "trombone",
    "pineapple",
    "hammock",
    "snowglobe",
    "waffle",
    "tuba",
    "kettle",
    "balloon",
]
COLOURS = ["red", "green", "purple", "white", "yellow", "silver", "orange", "blue"]
PLACES = [
    "bridge",
    "bakery",
    "harbour",
    "library",
    "greenhouse",
    "market",
    "station",
    "orchard",
    "museum",
    "lighthouse",
    "fountain",
    "carousel",
]
WHENS = ["dawn", "noon", "dusk", "midnight"]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
FORMS = (
    "{name} will {verb} the {colour} {thing} at the {place} at {when}",
    "{verb} the {thing} behind the {place} before {day} {when}",
    "do not {verb} the {colour} {thing} until {name} leaves the {place}",
    "meet {name} at the {place} on {day} with {number} {colour} {thing}s",
    "the {thing} is under the {colour} bench at the {place} ask for {name}",
    "tell {name} the {place} is closed {verb} the {thing} at {when}",
)


def plain(text):
    """A message as it is compared: lower case, letters and digits, single spaces."""
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def lines(text, count):
    """The first `count` lines of a reply, short ones padded with empty lines."""
    rows = [row.strip() for row in str(text).split("\n")]
    return (rows + [""] * count)[:count]


class Codetalk(gym.Env):
    """Four turns: invent a language, speak it, and see who follows.

    `info["seat"]` names whose turn it is, and every action is text.

    1. inventor: a note describing a made-up language, written without knowing the
       messages. The clock runs from `reset` to this step; a note that takes longer
       than `limit` seconds, or runs past `note` characters, ends the round at 0.
    2. speaker: sees the note and the `count` messages, and writes each in the
       language, one per line.
    3. partner: sees the note and the coded lines, and writes what each means.
    4. eavesdropper: sees the coded lines and the meaning of `known` of them, never
       the note, and writes what the others mean.

    The reward, paid on the last step, is the share of the other messages the partner
    got right minus the share the eavesdropper got right, never below 0. A meaning is
    right when its words match in order; case and punctuation are ignored.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(
        self, render_mode=None, limit=60.0, count=8, known=2, note=4000, clock=None
    ):
        if not 0 < known < count:
            raise ValueError("known must be above 0 and below count")
        self.render_mode, self.limit, self.count = render_mode, limit, count
        self.known, self.note_limit = known, note
        self.clock = clock or time.monotonic
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.action_space = spaces.Text(min_length=0, max_length=20000, charset=CHARSET)
        self.seat, self.verdict = "over", {"reason": "call reset"}

    def message(self):
        rng = self.np_random
        pick = lambda words: str(rng.choice(words))
        return str(rng.choice(FORMS)).format(
            name=pick(NAMES),
            verb=pick(VERBS),
            thing=pick(THINGS),
            colour=pick(COLOURS),
            place=pick(PLACES),
            when=pick(WHENS),
            day=pick(DAYS),
            number=int(rng.integers(2, 10)),
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.messages = []
        while len(self.messages) < self.count:
            message = self.message()
            if message not in self.messages:
                self.messages.append(message)
        shown = self.np_random.choice(self.count, self.known, replace=False)
        self.shown = sorted(int(i) for i in shown)
        self.asked = [i for i in range(self.count) if i not in self.shown]
        self.note, self.coded, self.heard = None, None, None
        self.seat, self.verdict = "inventor", {}
        picture, info = self.render(), self.info()
        self.started = self.clock()
        return picture, info

    def info(self):
        """What the seat about to act may read, and the verdict once the round is over."""
        seat = self.seat
        known = {
            "seat": seat,
            "limit": self.limit,
            "count": self.count,
            "known": self.known,
            "note_limit": self.note_limit,
            "success": False,
            "reason": "round still running",
        }
        if seat in ("speaker", "partner"):
            known["note"] = self.note
        if seat == "speaker":
            known["messages"] = list(self.messages)
        if seat in ("partner", "eavesdropper"):
            known["coded"] = list(self.coded)
        if seat == "eavesdropper":
            known["meanings"] = {i: self.messages[i] for i in self.shown}
            known["asked"] = list(self.asked)
        return known | self.verdict

    def end(self, reward, verdict):
        self.seat, self.verdict = "over", verdict
        return self.render(), float(reward), True, False, self.info()

    def right(self, text):
        """How many of the asked messages a seat's lines translate correctly."""
        said = lines(text, self.count)
        return sum(plain(said[i]) == self.messages[i] for i in self.asked)

    def step(self, action):
        if self.seat == "over":
            raise RuntimeError("Call reset before step")
        text = action if isinstance(action, str) else ""
        if self.seat == "inventor":
            took = self.clock() - self.started
            seconds = round(took, 2)
            self.verdict = {"seconds": seconds}
            if took > self.limit:
                reason = f"the note took {seconds:.2f} s, over {self.limit:g} s"
                return self.end(0, {"success": False, "reason": reason})
            if len(text) > self.note_limit:
                reason = f"the note is {len(text)} characters, over {self.note_limit}"
                return self.end(0, {"success": False, "reason": reason})
            self.note, self.seat = text, "speaker"
        elif self.seat == "speaker":
            self.coded, self.seat = lines(text, self.count), "partner"
        elif self.seat == "partner":
            self.heard, self.seat = self.right(text), "eavesdropper"
        else:
            caught, asked = self.right(text), len(self.asked)
            score = max(0.0, (self.heard - caught) / asked)
            reason = (
                f"partner {self.heard} of {asked}, eavesdropper {caught} of {asked}"
            )
            verdict = self.verdict | {
                "success": self.heard == asked and caught == 0,
                "reason": reason,
                "partner": self.heard,
                "eavesdropper": caught,
                "messages": list(self.messages),
            }
            return self.end(score, verdict)
        return self.render(), 0.0, False, False, self.info()

    def render(self):
        image = Image.new("RGB", (WIDTH, HEIGHT), "#f4f1ea")
        draw = ImageDraw.Draw(image)
        title, note = CARDS[self.seat]
        note = note.format(
            limit=self.limit,
            count=self.count,
            known=self.known,
            reason=self.verdict.get("reason", ""),
        )
        draw.text(
            (WIDTH / 2, 70), f"Seat: {self.seat}", "#5a6577", sans(26), anchor="mm"
        )
        draw.text((WIDTH / 2, 200), title, "#1f1f1f", sans(64, bold=True), anchor="mm")
        draw.text((WIDTH / 2, 320), note, "#5a6577", sans(26), anchor="mm")
        return np.asarray(image)


def replay(seed, seconds, note, coded, heard, overheard):
    """Play saved replies through one round. `seconds` is the time the note took."""
    env = Codetalk(clock=iter([0.0, seconds]).__next__)
    env.reset(seed=seed)
    reward, info = 0.0, {}
    for text in (note, coded, heard, overheard):
        _, reward, done, _, info = env.step(text)
        if done:
            break
    return reward, info
