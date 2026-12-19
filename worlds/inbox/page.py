"""Draw the inbox as screenshots of a mail client, a few emails to a page."""

import textwrap

import numpy as np
from PIL import Image, ImageDraw

from ..fonts import sans
from . import LETTERS, claim

WIDTH, HEIGHT = 1180, 1000
SIDE, TOP, PAD = 170, 64, 18
PAPER, CARD, INK, FAINT, LINE = "#f3f4f6", "#ffffff", "#1f2328", "#6b7280", "#d9dce1"
BLUE, STAMP = "#1a5fb4", "#8a5a00"
COLUMN = 100  # characters to a line of body text
TINTS = (
    "#c2410c",
    "#0f766e",
    "#6d28d9",
    "#be185d",
    "#1d4ed8",
    "#4d7c0f",
    "#b45309",
    "#334155",
)


def lines(puzzle, number):
    """One email as (style, text) rows."""
    email = puzzle["emails"][number]
    cause = puzzle["happenings"][email["cause"]]["name"][0]
    rows = [("stamp", f"Postmark {email['year']} · sent because {cause}")]
    rows.append(("body", email["opener"]))
    for index, rule in email["claims"]:
        for part in textwrap.wrap(claim(puzzle, index, rule), COLUMN):
            rows.append(("claim", part))
    for letter, option in enumerate(email["options"], 1):
        note = f"Reply {LETTERS[letter]}: “{option['text']}”"
        if option["quotes"] is not None:
            note += f"   (quotes #{option['quotes'] + 1})"
        rows.append(("reply", note))
    return rows


def tall(rows):
    return 58 + 24 * len(rows) + PAD


def frame(puzzle, page, count):
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, WIDTH, TOP), fill="#24292f")
    d.text(
        (22, TOP // 2), "Chronomail", font=sans(22, True), fill="#ffffff", anchor="lm"
    )
    d.text(
        (WIDTH - 22, TOP // 2),
        f"Inbox · {len(puzzle['emails'])} emails loaded · page {page} of {count}",
        font=sans(15),
        fill="#c9d1d9",
        anchor="rm",
    )
    d.rectangle((0, TOP, SIDE, HEIGHT), fill="#e8eaee")
    for k, (name, bold) in enumerate(
        (
            ("Inbox", True),
            ("Sent to the past", False),
            ("Held", False),
            ("Erased", False),
        )
    ):
        d.text(
            (22, TOP + 34 + 34 * k), name, font=sans(15, bold), fill=INK, anchor="lm"
        )
    y = TOP + 34 + 34 * 4 + 40
    d.text((22, y), "To do", font=sans(13, True), fill=FAINT, anchor="lm")
    for index, wanted in puzzle["goals"]:
        wish = puzzle["happenings"][index]["name"][0 if wanted else 1]
        for k, part in enumerate(textwrap.wrap(wish, 19)):
            y += 17 if k else 26
            d.text(
                (22, y),
                ("· " if not k else "  ") + part,
                font=sans(12),
                fill=INK,
                anchor="lm",
            )
    return image, d


def pages(puzzle, choices=None, sent=None, answered=None):
    """Screenshots that together show every email in full, in order.

    With `choices` (0 none, 1 A, 2 B per email) the picked replies are marked, and with
    `sent` the emails that no longer exist are stamped. With `answered`, the emails
    after that many are tagged as new and earlier ones left alone say so.
    """
    cards = [lines(puzzle, k) for k in range(len(puzzle["emails"]))]
    groups, used = [[]], TOP + PAD
    for number, rows in enumerate(cards):
        if groups[-1] and used + tall(rows) > HEIGHT:
            groups.append([])
            used = TOP + PAD
        groups[-1].append(number)
        used += tall(rows)
    people = list(dict.fromkeys(e["sender"] for e in puzzle["emails"]))
    shots = []
    for page, group in enumerate(groups, 1):
        image, d = frame(puzzle, page, len(groups))
        y = TOP + PAD
        for number in group:
            email, rows = puzzle["emails"][number], cards[number]
            box = (SIDE + PAD, y, WIDTH - PAD, y + tall(rows) - PAD)
            d.rounded_rectangle(box, 8, fill=CARD, outline=LINE)
            tint = TINTS[people.index(email["sender"]) % len(TINTS)]
            d.ellipse((box[0] + 14, y + 12, box[0] + 46, y + 44), fill=tint)
            d.text(
                (box[0] + 30, y + 28),
                email["sender"][0],
                font=sans(16, True),
                fill="#ffffff",
                anchor="mm",
            )
            d.text(
                (box[0] + 58, y + 28),
                f"#{number + 1}   {email['sender']}",
                font=sans(17, True),
                fill=INK,
                anchor="lm",
            )
            d.text(
                (box[2] - 16, y + 28),
                f"sent {email['year']}",
                font=sans(15),
                fill=FAINT,
                anchor="rm",
            )
            gone = sent is not None and not sent[number]
            picked = choices[number] if choices is not None else 0
            if gone:
                word = (
                    "PARADOX: REPLIED TO AN EMAIL NEVER SENT"
                    if picked
                    else "NEVER SENT"
                )
                d.text(
                    (box[2] - 110, y + 28),
                    word,
                    font=sans(15, True),
                    fill="#b42318" if picked else FAINT,
                    anchor="rm",
                )
            elif sent is not None and not picked:
                d.text(
                    (box[2] - 110, y + 28),
                    "UNANSWERED",
                    font=sans(15, True),
                    fill="#b42318",
                    anchor="rm",
                )
            old = answered is not None and number < answered
            if answered is not None and sent is None and (not old or not picked):
                d.text(
                    (box[2] - 110, y + 28),
                    "NO REPLY SENT" if old else "NEW",
                    font=sans(15, True),
                    fill=FAINT if old else BLUE,
                    anchor="rm",
                )
            for k, (style, text) in enumerate(rows):
                color = {"stamp": STAMP, "body": FAINT, "claim": INK, "reply": BLUE}[
                    style
                ]
                if (gone and style != "reply") or (
                    old and not picked and style == "reply"
                ):
                    color = "#b6bac2"
                if style == "reply" and picked:
                    mine = text.startswith(f"Reply {LETTERS[picked]}")
                    color = "#ffffff" if mine else "#b6bac2"
                    if mine:
                        wide = d.textlength(text, font=sans(15, True))
                        d.rounded_rectangle(
                            (
                                box[0] + 12,
                                y + 55 + 24 * k,
                                box[0] + 28 + wide,
                                y + 77 + 24 * k,
                            ),
                            6,
                            fill="#b42318" if gone else BLUE,
                        )
                d.text(
                    (box[0] + 20, y + 66 + 24 * k),
                    text,
                    font=sans(15, style == "reply"),
                    fill=color,
                    anchor="lm",
                )
            y += tall(rows)
        shots.append(np.asarray(image))
    return shots
