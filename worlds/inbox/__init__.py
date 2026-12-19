"""Answer emails from other years without erasing the reasons they were sent."""

import functools
import itertools
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .story import ADVICE, GOAL, HAPPENINGS, OPENERS, PEOPLE, RUIN, SELF

VARIANTS = {
    "12emails": {"emails": 12, "happenings": 18, "batches": (6, 3, 3)},
    "16emails": {"emails": 16, "happenings": 24, "batches": (7, 3, 3, 3)},
    "20emails": {"emails": 20, "happenings": 30, "batches": (7, 4, 3, 3, 3)},
}
LETTERS = "-AB"
LIARS = 2
DRIFT = 4  # how far, in emails, arrival strays from the order they were sent
RULES = (
    "Your inbox will hold {emails} emails sent from different years. They reach you in "
    "{batches} batches, and you must answer each batch before the next one loads: to each "
    "new email you send reply A, reply B or nothing, and that choice is final. A reply "
    "travels to the year its email was sent and changes what happens after that year, as "
    "the senders explain in what they write. Each email was sent because of one happening, "
    "named on its postmark; if your replies stop that happening, the email is never sent. "
    "A paradox is a reply to an email that is never sent, or a reply that quotes an email "
    "that is never sent. Every email that is still sent must get a reply, so send nothing "
    "only to emails your replies erase. Postmarks and years are reliable. What the senders "
    "write is not: exactly two senders are wrong about every happening they explain, and "
    "everyone else is right about every one. Senders and replies may mention emails that "
    "have not reached you yet; those will arrive, and you will be free to answer them as "
    "you like then. Until an honest sender has explained a happening you cannot know whether it "
    "happens. When all the replies are in there must be no paradox, and all of this must "
    "be true: {goal}. For each batch, exactly one answer is not ruled out by what has "
    "loaded so far."
)
TURN = (
    "Batch {batch} of {batches} has loaded: emails #{first} to #{last}. Your replies so "
    "far, to #1 onwards: {sent}. Submit {count} characters, one per new email in order: "
    "A, B, or - for no reply."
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


def twist(rng, rule):
    """The same rule with one condition turned round, so it is false somewhere."""
    kind, parts = rule
    pick = int(rng.integers(len(parts)))
    parts = [
        (where, index, wanted != (k == pick))
        for k, (where, index, wanted) in enumerate(parts)
    ]
    return kind, parts


def draft(rng, emails, happenings, batches):
    """One random inbox; `compose` keeps the ones that make a hard, fair puzzle."""
    order = ["h"] * happenings + ["m"] * emails
    while True:  # every email needs an earlier happening to cause it
        rng.shuffle(order)
        if order[0] == order[1] == "h" and order[-1] == "h" and order[-2] == "m":
            break
    years = np.sort(rng.choice(np.arange(1950, 2070), len(order), replace=False))
    names = [HAPPENINGS[i] for i in rng.permutation(len(HAPPENINGS))[:happenings]]
    names[-1] = GOAL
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
    # Emails are numbered in the order they reach you, not the order they were sent.
    # Roughly oldest first, but not in order: some reach you before earlier ones do.
    arrival = [
        int(m) for m in np.argsort(np.arange(emails) + rng.normal(0, DRIFT, emails))
    ]
    batch, start = {}, 0
    for number, size in enumerate(batches):
        for mail in arrival[start : start + size]:
            batch[mail] = number
        start += size
    # A happening is explained once the first email its rule mentions has loaded and
    # the happenings it rests on are explained.
    due = []
    for event in events:
        parts = event["rule"][1]
        first = min([batch[i[0]] for w, i, _ in parts if w == "reply"], default=0)
        due.append(max([first] + [due[i] for w, i, _ in parts if w == "happening"]))
    if any(due[mail["cause"]] > batch[m] for m, mail in enumerate(mails)):
        return None  # an email would load before anyone can say whether it is sent
    senders = [PEOPLE[i] for i in rng.permutation(len(PEOPLE))[: max(6, emails // 3)]]
    senders[0] = SELF
    liars = [senders[i] for i in rng.permutation(np.arange(1, len(senders)))[:LIARS]]
    truthful = [name for name in senders if name not in liars]
    opening = arrival[: batches[0]]
    for k, mail in enumerate(
        opening
    ):  # both liars and the rest write in the first batch
        mails[mail]["sender"] = (liars + truthful)[k % len(senders)]
    for mail in arrival[batches[0] :]:
        mails[mail]["sender"] = senders[int(rng.integers(len(senders)))]
    for mail, email in enumerate(mails):
        email["opener"] = OPENERS[int(rng.integers(len(OPENERS)))]
        email["claims"] = []
        email["options"] = []
        for _ in (1, 2):
            others = [k for k in range(emails) if k != mail]
            quotes = int(rng.choice(others)) if rng.random() < 0.45 else None
            email["options"].append({"text": advice.pop(), "quotes": quotes})
    told = {}
    for index, event in enumerate(events):
        honest = [
            m
            for m, e in enumerate(mails)
            if e["sender"] not in liars and batch[m] == due[index]
        ]
        if not honest:
            return None
        told[index] = int(rng.choice(honest))
        mails[told[index]]["claims"].append((index, event["rule"]))
    spare = [int(i) for i in rng.permutation(happenings) if events[i]["rule"][1]]
    for liar in liars:  # each is caught in the first batch by three different people
        mine = [m for m in opening if mails[m]["sender"] == liar]
        crossed = []
        for _ in range(3):
            fresh = [
                i
                for i in spare
                if due[i] == 0 and mails[told[i]]["sender"] not in crossed
            ]
            if not fresh:
                return None
            spare.remove(fresh[0])
            crossed.append(mails[told[fresh[0]]]["sender"])
            rule = twist(rng, events[fresh[0]]["rule"])
            mails[int(rng.choice(mine))]["claims"].append((fresh[0], rule))
    for m in arrival[batches[0] :]:  # and goes on being wrong afterwards
        known = [i for i in spare if due[i] <= batch[m]]
        if mails[m]["sender"] in liars and known:
            spare.remove(known[0])
            mails[m]["claims"].append((known[0], twist(rng, events[known[0]]["rule"])))
    # Renumber everything by arrival.
    number = {old: new for new, old in enumerate(arrival)}

    def moved(rule):
        kind, parts = rule
        return kind, [
            (w, (number[i[0]], i[1]) if w == "reply" else i, wanted)
            for w, i, wanted in parts
        ]

    for event in events:
        event["rule"] = moved(event["rule"])
    for email in mails:
        email["claims"] = [(i, moved(rule)) for i, rule in email["claims"]]
        for option in email["options"]:
            if option["quotes"] is not None:
                option["quotes"] = number[option["quotes"]]
        del email["after"]
    return {
        "happenings": events,
        "emails": [mails[old] for old in arrival],
        "goals": [(happenings - 1, True), (happenings - 2, False)],
        "liars": liars,
        "batches": tuple(batches),
        "due": due,
    }


def suspects(puzzle):
    """Every pair of senders that, if set aside, leaves the rest agreeing with each other."""
    said = {}
    for mail in puzzle["emails"]:
        for index, rule in mail["claims"]:
            said.setdefault(index, {}).setdefault(repr(rule), set()).add(mail["sender"])
    people = sorted({mail["sender"] for mail in puzzle["emails"]})
    return [
        pair
        for pair in itertools.combinations(people, LIARS)
        if all(
            sum(bool(who - set(pair)) for who in versions.values()) <= 1
            for versions in said.values()
        )
    ]


def view(puzzle, upto):
    """The inbox as it stands when the first `upto` emails have loaded."""
    return puzzle | {"emails": puzzle["emails"][:upto]}


def settle(rng, puzzle):
    """Fix the answer batch by batch, adding wishes until each batch has just one.

    At each batch every way to answer the new emails is tried against everything that
    can be checked so far, with the replies to emails that are mentioned but not yet
    loaded left open. Wishes about explained happenings are added until one way is
    left, so what has loaded always settles the batch.
    """
    events, mails, due = puzzle["happenings"], puzzle["emails"], puzzle["due"]
    count = len(mails)
    if suspects(view(puzzle, puzzle["batches"][0])) != [tuple(sorted(puzzle["liars"]))]:
        return False  # the first batch alone must show who the two are
    rules = [event["rule"] for event in events]
    answer, low = np.zeros(count, dtype=np.int8), 0
    for number, size in enumerate(puzzle["batches"]):
        high = low + size
        known = [i for i in range(len(events)) if due[i] <= number]
        later = sorted(
            {
                i[0]
                for h in known
                for w, i, _ in rules[h][1]
                if w == "reply" and i[0] >= high
            }
        )
        free = list(range(low, high)) + later
        if len(free) > 12:
            return False
        grid = np.zeros((3 ** len(free), count), dtype=np.int8)
        grid[:] = answer
        grid[:, free] = (
            np.indices((3,) * len(free), dtype=np.int8).reshape(len(free), -1).T
        )
        sent = {(m, k): grid[:, m] == k for m in range(count) for k in (1, 2)}
        happened = []
        for rule in rules:
            happened.append(np.broadcast_to(holds(rule, happened, sent), len(grid)))
        fine = np.ones(len(grid), dtype=bool)
        for m in range(high):
            there = happened[mails[m]["cause"]]
            fine &= (grid[:, m] > 0) == there
            for letter, option in enumerate(mails[m]["options"], 1):
                if option["quotes"] is not None and option["quotes"] < high:
                    quoted = happened[mails[option["quotes"]]["cause"]]
                    fine &= ~((grid[:, m] == letter) & ~quoted)
        for index, wanted in puzzle["goals"]:
            if due[index] <= number:
                fine &= happened[index] == wanted
        code = (grid[:, low:high] * 3 ** np.arange(size)).sum(axis=1)
        ways = np.unique(code[fine])
        for pick in rng.permutation(ways)[:6]:
            left, wishes = fine.copy(), []
            while len(np.unique(code[left])) > 1:
                taken = {i for i, _ in puzzle["goals"] + wishes}
                best = None
                for index in known:
                    if index in taken:
                        continue
                    for wanted in (True, False):
                        keep = left & (happened[index] == wanted)
                        if keep[code == pick].any():
                            score = len(np.unique(code[keep]))
                            if best is None or score < best[0]:
                                best = (score, index, wanted, keep)
                if best is None or best[0] == len(np.unique(code[left])):
                    break
                wishes.append(best[1:3])
                left = best[3]
            else:
                puzzle["goals"] = puzzle["goals"] + wishes
                answer[low:high] = grid[np.argmax(code == pick), low:high]
                break
        else:
            return False
        low = high
    if len(puzzle["goals"]) > 2 + 2 * len(puzzle["batches"]):
        return False
    if not count // 5 <= (answer == 0).sum() <= count // 2:
        return False  # some emails have to be erased, most have to be answered
    if not wins(puzzle, answer):
        return False
    for trusted in (puzzle["liars"][:1], puzzle["liars"][1:], puzzle["liars"]):
        believed = list(rules)
        for mail in mails:
            if mail["sender"] in trusted:
                for index, rule in mail["claims"]:
                    believed[index] = rule
        if wins(puzzle, answer, believed):
            return False  # the answer must not also work for someone a liar fooled
    puzzle["answer"] = "".join(LETTERS[c] for c in answer)
    return True


def compose(rng, emails, happenings, batches):
    while True:
        puzzle = draft(rng, emails, happenings, batches)
        if puzzle and settle(rng, puzzle):
            return puzzle


def clause(puzzle, part):
    where, index, wanted = part
    if where == "reply":
        mail, letter = index
        verb = "send" if wanted else "do not send"
        return f"you {verb} reply {LETTERS[letter]} to #{mail + 1}"
    return puzzle["happenings"][index]["name"][0 if wanted else 1]


SAYINGS = {
    "all": (
        "{Name} only if {all}. If any part of that fails, it does not.",
        "Remember that {name} only when {all}; miss any part of that and it does not.",
        (
            "I can promise that {name} provided {all}, and I can promise the opposite if any "
            "of that fails."
        ),
    ),
    "any": (
        "{Name} if {any}. Any one of those is enough; with none of them it does not.",
        (
            "It only takes one of these for it to be true that {name}: {any}. If none of "
            "them is so, it does not happen."
        ),
        (
            "Mark my words, {name} so long as at least one of these is true: {any}. "
            "Otherwise it does not."
        ),
    ),
    "one": (
        (
            "{Name} if exactly one of these is true, and not if none or more than one is: "
            "{each}."
        ),
        (
            "Here is the odd part. {Name} when just one of these is so: {each}. If more than "
            "one is so, or none, it does not."
        ),
        (
            "It is one or the other, never several: {name} only when exactly one of the "
            "following is true: {each}. In every other case it does not."
        ),
    ),
}


def claim(puzzle, index, rule):
    """What a sender writes about one happening, as a sentence in their email."""
    kind, parts = rule
    name = puzzle["happenings"][index]["name"][0]
    words = [clause(puzzle, part) for part in parts]
    saying = SAYINGS[kind][index % 3]
    if not words:
        saying = "{Name} whatever you send; nothing you do changes that."
    elif len(words) == 1:
        saying = "{Name} if {each}, and not otherwise."
    return saying.format(
        name=name,
        Name=name[0].upper() + name[1:],
        all="; and ".join(words),
        any="; or ".join(words),
        each="; ".join(words),
    )


def goal(puzzle):
    names = [
        puzzle["happenings"][i]["name"][0 if wanted else 1]
        for i, wanted in puzzle["goals"]
    ]
    return "; ".join(names)


class Inbox(gym.Env):
    """One set of replies per episode, replayed in date order."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None, emails=12, happenings=18, batches=(6, 3, 3)):
        batches = tuple(int(size) for size in batches)
        if not 9 <= emails <= 20:
            raise ValueError("An inbox has 9 to 20 emails")
        if sum(batches) != emails or batches[0] < 6 or min(batches) < 1:
            raise ValueError("Batches hold every email once, six or more in the first")
        if not emails + 2 <= happenings <= len(HAPPENINGS):
            raise ValueError(
                f"Happenings run from two more than the emails to {len(HAPPENINGS)}"
            )
        from .page import HEIGHT, WIDTH

        self.render_mode = render_mode
        self.size = (emails, happenings, batches)
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), np.uint8)
        self.action_space = spaces.Text(
            min_length=1, max_length=max(batches), charset="AB-"
        )
        self.verdict = {}  # closed until reset

    def _load(self):
        """Show the emails that have reached you, with the replies already sent."""
        from .page import pages

        batches = self.size[2]
        turn = sum(1 for size in np.cumsum(batches) if size <= len(self.sent))
        first = len(self.sent)
        last = first + batches[turn]
        choices = [LETTERS.index(c) for c in self.sent] + [0] * (last - first)
        self.pages = pages(view(self.puzzle, last), choices, answered=first)
        return {
            "statement": RULES.format(
                emails=self.size[0], batches=len(batches), goal=goal(self.puzzle)
            )
            + " "
            + TURN.format(
                batch=turn + 1,
                batches=len(batches),
                first=first + 1,
                last=last,
                sent=self.sent or "none yet",
                count=last - first,
            ),
            "pages": self.pages,
            "emails": last - first,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.puzzle = compose(self.np_random, *self.size)
        self.sent, self.verdict = "", None
        info = self._load()
        return self.pages[0], info

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("The replies have already been sent")
        count, sizes = self.size[0], np.cumsum(self.size[2])
        ends = [int(size) - len(self.sent) for size in sizes if size > len(self.sent)]
        whole = not self.sent and isinstance(action, str) and len(action) == count
        if (
            not isinstance(action, str)
            or len(action) not in (ends[0], count if whole else ends[0])
            or set(action) - set(LETTERS)
        ):
            raise ValueError(f"Submit {ends[0]} characters from A, B and -")
        self.sent += action
        if len(self.sent) < count:
            info = self._load()
            return self.pages[0], 0.0, False, False, info
        choices = np.array([LETTERS.index(c) for c in self.sent])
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
