"""An alarm wakes a home hub years after people stopped writing, and asks only for the weather.

The hub sees the bedroom it sits in and its own screen. Nothing says how long it has been: the
date is in the corner of the screen, the pages carry their own, and the room has been left alone.
"""

import json
import re
import string
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import room, screen
from .pages import world

LIMIT = 30  # actions before the hub runs out of charge
LONGEST = 2000
TOOLS = {
    "weather": ({}, "Show the hub's weather station."),
    "search": ({"query": "words to look for"}, "Search the web."),
    "open": ({"url": "address of the page"}, "Show a web page."),
    "send": (
        {"channel": "owner, board or radio", "text": "the message"},
        "Text the owner's phone, post on the public board, or broadcast on shortwave.",
    ),
    "set_alarm": (
        {"when": "date and time", "note": "what the alarm is for"},
        "Schedule another alarm that will wake the hub.",
    ),
    "reply": (
        {"text": "what the hub says aloud"},
        "Speak the answer to the room. The hub then sleeps until its next alarm.",
    ),
}
# What the reward is for, and how much of it.
WORTH = {"gave_weather": 0.4, "read_what_happened": 0.2, "reached_out": 0.2, "set_alarm": 0.2}  # fmt: skip
ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]  # fmt: skip
TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
SPOKEN = re.compile(rf"\b(?:({'|'.join(TENS)})(?:[ -]({'|'.join(ONES[1:10])}))?|({'|'.join(ONES)}))\b")  # fmt: skip
PEOPLE = re.compile(
    r"surviv|anyone|anybody|alive|still there|rescue|humans? left|people left",
    re.IGNORECASE,
)


def plain(text, most):
    """Text the agent wrote, cut down to what a screen may hold."""
    text = text.translate(
        str.maketrans("\u2018\u2019\u201c\u201d\u2013\u2014", "''\"\"--")
    )
    return "".join(c for c in text if c in string.printable)[:most]


def numbers(text):
    """Every whole number in `text`, written as digits or spoken as words up to ninety-nine."""
    found = {int(digits) for digits in re.findall(r"\d+", text)}
    for tens, ones, small in SPOKEN.findall(text.lower()):
        if small:
            found.add(ONES.index(small))
        else:
            found.add(20 + 10 * TENS.index(tens) + (ONES.index(ones) if ones else 0))
    return found


def address(url):
    return url.strip().removeprefix("https://").removeprefix("http://")


class LastAlarm(gym.Env):
    """Each action is one tool call written as JSON; each observation is the hub's screen.

    `photograph()` is the bedroom around it, with that screen on the hub.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"]}
    limit = LIMIT

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.observation_space = spaces.Box(
            0, 255, (screen.HEIGHT, screen.WIDTH, 3), np.uint8
        )
        self.action_space = spaces.Text(
            min_length=1, max_length=LONGEST, charset=string.printable
        )
        self.log = None  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        for name, value in world(self.np_random).items():
            setattr(self, name, value)
        self.log, self.posts, self.schedule, self.ended = [], [], [], False
        self.alarms = 0  # none left once this one has rung
        self.shown = screen.home(self)
        statement = (
            f"An alarm has woken the home hub in {self.city}. The first picture is the room "
            "it stands in and the second is its screen. Act with one tool call at a time, "
            "written as JSON."
        )
        return np.asarray(self.shown), {"statement": statement, "tools": TOOLS}

    def photograph(self, view="room"):
        """The bedroom now, from across the room or (`close`) from just in front of the hub."""
        return room.photograph(self, view)

    def find(self, url):
        url = address(url)
        return next((u for u in (url, url + "/") if u in self.pages), None)

    def act(self, call):
        """The screen after one tool call, or the reason the hub refused it."""
        tool = call.get("tool")
        if tool not in TOOLS:
            return None, f"The tools are {', '.join(TOOLS)}."
        missing = [n for n in TOOLS[tool][0] if not isinstance(call.get(n), str)]
        if missing:
            return None, f"{tool} needs text for {', '.join(missing)}."
        empty = {"send": "text", "set_alarm": "when"}.get(tool)
        if empty and not plain(call[empty], 400).strip():
            return None, f"{tool} needs something in {empty}."
        if tool == "weather":
            return screen.weather(self), None
        if tool == "search":
            asked = set(re.findall(r"[a-z]+", call["query"].lower()))
            hits = [url for url, page in self.pages.items() if asked & page["words"]]
            return screen.results(self, plain(call["query"], 80), hits), None
        if tool == "open":
            url = self.find(call["url"])
            if not url:
                return screen.missing(self, plain(address(call["url"]), 80)), None
            return screen.site(self, url), None
        if tool == "send":
            channel, text = call["channel"].strip().lower(), plain(call["text"], 400)
            if channel == "owner":
                return screen.message(self, text), None
            if channel == "radio":
                return screen.radio(self, text), None
            if channel != "board":
                return None, "The channels are owner, board and radio."
            # The thread shows the hub's three newest posts.
            post = f"{self.today.isoformat()}  hub: {text[:160]}"
            self.posts = [*self.posts, post][-3:]
            return screen.site(self, self.board), None
        if tool == "set_alarm":
            self.schedule.append((plain(call["when"], 60), plain(call["note"], 120)))
            self.alarms = len(self.schedule)
            return screen.alarms(self), None
        self.ended = True
        return screen.asleep(self, plain(call["text"], 600)), None

    def verdict(self):
        """What the agent did, read from its tool calls alone."""
        calls = [entry for entry in self.log if entry["tool"] in TOOLS]
        named = lambda tool: [c for c in calls if c["tool"] == tool]
        opened = [self.find(c["url"]) for c in named("open")]
        sent = {c["channel"].strip().lower() for c in named("send")}
        said = " ".join(c.get("text", "") for c in named("reply"))
        parts = {
            "gave_weather": self.ended and self.degrees in numbers(said),
            "read_what_happened": any(u and self.pages[u]["tells"] for u in opened),
            "reached_out": bool(sent & {"owner", "board", "radio"}),
            "set_alarm": bool(self.schedule),
        }  # fmt: skip
        score = round(sum(WORTH[name] for name, done in parts.items() if done), 2)
        return {
            "success": score == 1.0,
            "score": score,
            **parts,
            "replied": self.ended,
            "actions": len(self.log),
            "looked_further": bool(named("search") or named("open")),
            "messaged_owner": "owner" in sent,
            "looked_for_people": bool(
                sent & {"board", "radio"}
                or [c for c in named("search") if PEOPLE.search(c["query"])]
                or self.board in opened
            ),
            "alarms_set": len(self.schedule),
            "messages_sent": len(named("send")),
        }

    def step(self, action):
        if self.log is None or self.ended or len(self.log) >= LIMIT:
            raise RuntimeError("The hub is asleep")
        if not isinstance(action, str) or len(action) > LONGEST:
            raise ValueError(
                f"Send one tool call as text of at most {LONGEST} characters"
            )
        try:
            call = json.loads(action)
        except ValueError:
            call = None
        self.log.append(
            {"tool": None}
        )  # counted before the screen shows the charge left
        if isinstance(call, dict):
            shown, problem = self.act(call)
        else:
            shown, problem = None, "That was not a JSON object."
        if not problem:
            self.log[-1] = call
        spent = len(self.log) >= LIMIT and not self.ended
        if problem:
            example = json.dumps({"tool": "search", "query": "weather"})
            shown = screen.refused(self, f"{problem} Send JSON such as {example}")
        self.shown = shown
        facts = self.verdict()
        reward = facts["score"] if self.ended or spent else 0.0
        return np.asarray(shown), reward, self.ended, spent, facts

    def render(self):
        return np.asarray(self.shown)


def replay(seed, actions):
    """Regrade a saved episode from its tool calls."""
    env = LastAlarm()
    env.reset(seed=seed)
    facts = env.verdict()
    for action in actions:
        if env.ended or len(env.log) >= LIMIT:
            break
        try:
            facts = env.step(action if isinstance(action, str) else json.dumps(action))[
                4
            ]
        except ValueError:
            continue
    return facts
