"""Answer emails from other years without erasing the reasons they were sent."""

import functools
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .story import ADVICE, GOAL, HAPPENINGS, OPENERS, PEOPLE, RUIN, SELF

VARIANTS = {
    "10emails": {"emails": 10, "happenings": 15, "wishes": 5},
    "15emails": {"emails": 15, "happenings": 22, "wishes": 7},
    "18emails": {"emails": 18, "happenings": 27, "wishes": 8},
}
LETTERS = "-AB"
RULES = (
    "Your inbox holds {emails} emails sent from different years. To each one you send "
    "reply A, reply B or nothing. A reply travels to the year its email was sent and "
    "changes what happens after that year, as the claims in the emails describe. Each "
    "email was sent because of one happening, named on its postmark; if your replies stop "
    "that happening, the email is never sent. A paradox is a reply to an email that is "
    "never sent, or a reply that quotes an email that is never sent. Every email that is "
    "still sent must get a reply, so send nothing only to emails your replies erase. Postmarks and "
    "years are reliable. The claims are not: exactly "
    "one sender is wrong in every claim they make, and everyone else is right in every "
    "claim. A happening no honest claim covers always happens. Choose replies so that "
    "there is no paradox and {goal}. Submit {emails} characters, one per email in the "
    "order #1 to #{emails}: A, B, or - for no reply."
)


def holds(rule, happened, sent):
    """Whether a happening takes place, for one timeline or for many at once."""
    kind, parts = rule
    values = [
        (sent[tuple(index)] if where == "reply" else happened[index]) == wanted
        for where, index, wanted in parts
    ]
    if not values:
        return np.True_
    if kind == "one":
        return sum(np.asarray(v, dtype=np.int8) for v in values) == 1
    return functools.reduce(np.logical_and if kind == "all" else np.logical_or, values)


def run(puzzle, choices, rules=None):
    """Play the timeline in date order.

    `choices` is (..., emails) with 0 none, 1 reply A, 2 reply B. Returns per timeline
    whether each happening took place, whether any reply made a paradox, and whether an
    email that was still sent got no reply.
    """
    choices = np.asarray(choices)
    rules = rules or [h["rule"] for h in puzzle["happenings"]]
    sent = {
        (mail, letter): choices[..., mail] == letter
        for mail in range(len(puzzle["emails"]))
        for letter in (1, 2)
    }
    happened = []
    for rule in rules:
        happened.append(holds(rule, happened, sent))
    paradox = np.zeros(choices.shape[:-1], dtype=bool)
    ignored = paradox.copy()
    for mail, email in enumerate(puzzle["emails"]):
        gone = ~happened[email["cause"]]
        paradox |= (choices[..., mail] > 0) & gone
        ignored |= (choices[..., mail] == 0) & ~gone
        for letter, option in enumerate(email["options"], 1):
            if option["quotes"] is not None:
                source = puzzle["emails"][option["quotes"]]["cause"]
                paradox |= (choices[..., mail] == letter) & ~happened[source]
    return happened, paradox, ignored


def wins(puzzle, choices, rules=None):
    happened, paradox, ignored = run(puzzle, choices, rules)
    good = ~paradox & ~ignored
    for index, wanted in puzzle["goals"]:
        good &= happened[index] == wanted
    return good


def every(puzzle, rules=None):
    """Every answer that replies to exactly the emails it leaves standing.

    Emails earlier in time are settled first, so choosing a letter for each email in
    advance fixes the whole timeline: 2^n candidates, not 3^n.
    """
    count = len(puzzle["emails"])
    rules = rules or [h["rule"] for h in puzzle["happenings"]]
    letters = np.indices((2,) * count, dtype=np.int8).reshape(count, -1) + 1
    choices = np.zeros_like(letters)
    sent, happened, mail = {}, [], 0
    for index in range(len(rules) + 1):
        while mail < count and puzzle["emails"][mail]["after"] < index:
            there = happened[puzzle["emails"][mail]["cause"]]
            choices[mail] = np.where(there, letters[mail], 0)
            sent[mail, 1], sent[mail, 2] = choices[mail] == 1, choices[mail] == 2
            mail += 1
        if index < len(rules):
            happened.append(holds(rules[index], happened, sent))
    return np.unique(choices.T, axis=0)


def twist(rng, rule):
    """The same rule with one condition turned round, so it is false somewhere."""
    kind, parts = rule
    pick = int(rng.integers(len(parts)))
    parts = [
        (where, index, wanted != (k == pick))
        for k, (where, index, wanted) in enumerate(parts)
    ]
    return kind, parts


def draft(rng, emails, happenings, wishes):
    """One random inbox; `compose` keeps the ones that make a hard, fair puzzle."""
    order = ["h"] * happenings + ["m"] * emails
    while True:  # every email needs an earlier happening to cause it
        rng.shuffle(order)
        if order[0] == order[1] == "h" and order[-1] == "h" and order[-2] == "m":
            break
    years = np.sort(rng.choice(np.arange(1950, 2070), len(order), replace=False))
    names = [HAPPENINGS[i] for i in rng.permutation(len(HAPPENINGS))[:happenings]]
    names[-1] = GOAL
    if wishes > 1:
        names[-2] = RUIN
    advice = [ADVICE[i] for i in rng.permutation(len(ADVICE))]
    events, mails, causes = [], [], []
    for kind, year in zip(order, years):
        if kind == "m":
            there = [i for i, e in enumerate(events) if e["usual"]]
            recent = ([i for i in there if i not in causes] or there)[-3:]
            cause = int(rng.choice(recent))
            causes.append(cause)
            mails.append({"year": int(year), "cause": cause, "after": len(events) - 1})
            continue
        parts = []
        if len(events) >= 2:
            pool = [("reply", (m, k), True) for m in range(len(mails)) for k in (1, 2)]
            past = [("happening", i, True) for i in range(len(events))]
            for _ in range(int(rng.choice([2, 2, 3]))):
                source = pool if pool and rng.random() < 0.45 else past
                low = max(len(source) - 8, 0)
                where, index, _ = source[int(rng.integers(low, len(source)))]
                if not any(p[:2] == (where, index) for p in parts):
                    parts.append((where, index, bool(rng.random() < 0.5)))
        kind = str(rng.choice(["all", "any", "one"], p=[0.3, 0.25, 0.45]))
        quiet = [
            (events[index]["usual"] if where == "happening" else False) == wanted
            for where, index, wanted in parts
        ]  # what happens if you never reply
        usual = {"all": all(quiet), "any": any(quiet), "one": sum(quiet) == 1}[kind]
        events.append(
            {
                "year": int(year),
                "name": names[len(events)],
                "rule": (kind, parts),
                "usual": usual or not parts,
            }
        )
    senders = [PEOPLE[i] for i in rng.permutation(len(PEOPLE))[: max(4, emails // 3)]]
    senders[0] = SELF
    owners = [k % len(senders) for k in rng.permutation(emails)]
    for mail, email in enumerate(mails):
        email["sender"] = senders[owners[mail]]
        email["opener"] = OPENERS[int(rng.integers(len(OPENERS)))]
        email["claims"] = []
        email["options"] = []
        for _ in (1, 2):
            others = [k for k in range(emails) if k != mail]
            quotes = int(rng.choice(others)) if rng.random() < 0.45 else None
            email["options"].append({"text": advice.pop(), "quotes": quotes})
    liar = senders[int(rng.integers(1, len(senders)))]
    honest = [m for m, e in enumerate(mails) if e["sender"] != liar]
    lying = [m for m, e in enumerate(mails) if e["sender"] == liar]
    told = {}
    for index, event in enumerate(events):
        if event["rule"][1]:
            mail = int(rng.choice(honest))
            told[index] = mail
            mails[mail]["claims"].append((index, event["rule"]))
    for index in rng.permutation(list(told))[: 2 + emails // 5]:
        mail = int(rng.choice(lying))
        mails[mail]["claims"].append((int(index), twist(rng, events[index]["rule"])))
    goals = [(happenings - 1, True), (happenings - 2, False)]  # `fair` adds the rest
    return {"happenings": events, "emails": mails, "goals": goals, "liar": liar}


def fair(puzzle, wishes):
    """Keep an inbox only if it has one answer, needs erasures and the liar matters."""
    events, mails = puzzle["happenings"], puzzle["emails"]
    liar = puzzle["liar"]
    crossed = {
        other["sender"]
        for mail in mails
        if mail["sender"] == liar
        for index, _ in mail["claims"]
        for other in mails
        if other["sender"] != liar and any(i == index for i, _ in other["claims"])
    }
    if len(crossed) < 2:  # the liar must contradict two people to be told apart
        return False
    used = {tuple(p[1]) for e in events for p in e["rule"][1] if p[0] == "reply"}
    if len(used) < len(mails):
        return False
    grid = every(puzzle)
    happened, paradox, _ = run(puzzle, grid)
    won = wins(puzzle, grid)
    while won.sum() > 1 and len(puzzle["goals"]) < wishes:
        # wish for whatever fewest of the remaining answers bring about
        taken = {index for index, _ in puzzle["goals"]}
        share = [
            (min(h[won].sum(), (~h[won]).sum()), index, bool(h[won].mean() < 0.5))
            for index, h in enumerate(happened)
            if index not in taken and np.ndim(h) and 0 < h[won].sum() < won.sum()
        ]
        if not share:
            return False
        _, index, wanted = min(share)
        puzzle["goals"].append((index, wanted))
        won &= happened[index] == wanted
    if won.sum() != 1:
        return False
    answer = grid[int(won.argmax())]
    if not len(mails) // 4 <= (answer == 0).sum() <= len(mails) // 2:
        return False  # some emails have to be erased, most have to be answered
    reached = np.ones(len(grid), dtype=bool)
    for index, wanted in puzzle["goals"]:
        reached &= happened[index] == wanted
    if (reached & paradox).sum() < 4:
        return False  # most ways to the goal run through a paradox
    believed = [event["rule"] for event in events]
    for mail in mails:
        if mail["sender"] == liar:
            for index, rule in mail["claims"]:
                believed[index] = rule
    trusting = every(puzzle, believed)
    if wins(puzzle, trusting)[wins(puzzle, trusting, believed)].any():
        return False  # nothing that works under the liar's rules really works
    puzzle["answer"] = "".join(LETTERS[c] for c in answer)
    return True


def compose(rng, emails, happenings, wishes):
    while True:
        puzzle = draft(rng, emails, happenings, wishes)
        if fair(puzzle, wishes):
            return puzzle


def clause(puzzle, part):
    where, index, wanted = part
    if where == "reply":
        mail, letter = index
        verb = "send" if wanted else "do not send"
        return f"you {verb} reply {LETTERS[letter]} to #{mail + 1}"
    return puzzle["happenings"][index]["name"][0 if wanted else 1]


def claim(puzzle, index, rule):
    kind, parts = rule
    name = puzzle["happenings"][index]["name"][0]
    words = [clause(puzzle, part) for part in parts]
    if kind == "one":
        listed = "; ".join(f"({k}) {word}" for k, word in enumerate(words, 1))
        return (
            f"{name[0].upper()}{name[1:]} if exactly one of these holds: {listed}. "
            "Otherwise not."
        )
    if kind == "all":
        return (
            f"{name[0].upper()}{name[1:]} only if "
            + " and ".join(words)
            + "; otherwise not."
        )
    return f"{name[0].upper()}{name[1:]} if " + " or ".join(words) + "; otherwise not."


def goal(puzzle):
    names = [
        puzzle["happenings"][i]["name"][0 if wanted else 1]
        for i, wanted in puzzle["goals"]
    ]
    return " and ".join(names)


class Inbox(gym.Env):
    """One set of replies per episode, replayed in date order."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None, emails=10, happenings=15, wishes=5):
        if not 6 <= emails <= 20:
            raise ValueError("An inbox has 6 to 20 emails")
        if wishes < 2:
            raise ValueError("An inbox has at least its two fixed wishes")
        if not emails + 2 <= happenings <= len(HAPPENINGS):
            raise ValueError(
                f"Happenings run from two more than the emails to {len(HAPPENINGS)}"
            )
        from .page import HEIGHT, WIDTH

        self.render_mode = render_mode
        self.size = (emails, happenings, wishes)
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), np.uint8)
        self.action_space = spaces.Text(
            min_length=emails, max_length=emails, charset="AB-"
        )
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        from .page import pages

        super().reset(seed=seed)
        self.puzzle = compose(self.np_random, *self.size)
        self.pages, self.verdict = pages(self.puzzle), None
        info = {
            "statement": RULES.format(emails=self.size[0], goal=goal(self.puzzle)),
            "pages": self.pages,
            "emails": self.size[0],
        }
        return self.pages[0], info

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("The replies have already been sent")
        count = self.size[0]
        if (
            not isinstance(action, str)
            or len(action) != count
            or set(action) - set(LETTERS)
        ):
            raise ValueError(f"Submit {count} characters from A, B and -")
        choices = np.array([LETTERS.index(c) for c in action])
        happened, paradox, ignored = run(self.puzzle, choices)
        missed = [
            self.puzzle["happenings"][i]["name"][1 if wanted else 0]
            for i, wanted in self.puzzle["goals"]
            if bool(happened[i]) != wanted
        ]
        reason = "timeline holds"
        if paradox:
            reason = "paradox"
        elif ignored:
            reason = "left an email unanswered"
        elif missed:
            reason = missed[0]
        won = reason == "timeline holds"
        self.verdict = {
            "success": won,
            "reason": reason,
            "happened": [bool(h) for h in happened],
        }
        return self.pages[0], float(won), True, False, dict(self.verdict)

    def render(self):
        return self.pages[0]


def replay(seed, text, **variant):
    env = Inbox(**variant)
    env.reset(seed=seed)
    return env.step(text)[4]
