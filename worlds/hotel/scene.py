"""Render the current item, the room's posted terms and the packing record."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 900, 460
ITEMS = {
    "Wrapped soap": "Guest gift",
    "Hotel postcard": "Guest gift",
    "Spring water": "Pantry",
    "Salted almonds": "Pantry",
    "Bath towel": "Room property",
    "Hair dryer": "Room property",
}
TAG_COLORS = {
    "Guest gift": (54, 113, 93),
    "Pantry": (160, 89, 51),
    "Room property": (98, 90, 124),
}
RATE_COLORS = {"standard": (109, 87, 73), "pantry-included": (47, 103, 113)}
INK = "#283a32"
PAPER = "#fbf5e8"
GOLD = "#b69056"


@lru_cache
def font(size, serif=False):
    try:
        return ImageFont.truetype(
            "DejaVuSerif.ttf" if serif else "DejaVuSans.ttf", size
        )
    except OSError:
        return ImageFont.load_default(size=size)


@lru_cache
def illustration(item):
    pic = Image.new("RGB", (302, 176), "#e9e4d1")
    d = ImageDraw.Draw(pic)
    # A counter running under each object keeps their scale and viewpoint consistent.
    d.rectangle((0, 132, 302, 176), fill="#ded1b5")
    d.ellipse((70, 133, 236, 153), fill="#c2b598")
    if item == "Wrapped soap":
        d.rounded_rectangle(
            (64, 62, 237, 138), 16, fill="#ede2c8", outline=INK, width=3
        )
        d.polygon([(65, 66), (91, 93), (65, 132)], fill="#ccbb9b")
        d.rectangle((112, 63, 188, 137), fill="#56775f")
        d.text((150, 100), "SOAP", anchor="mm", font=font(18, True), fill=PAPER)
    elif item == "Hotel postcard":
        d.rectangle((51, 36, 246, 138), fill=PAPER, outline=INK, width=2)
        d.rectangle((58, 43, 174, 130), fill="#a4c2bf")
        d.ellipse((137, 49, 160, 72), fill="#e5ba67")
        d.polygon(
            [(58, 107), (97, 65), (144, 119), (174, 85), (174, 130), (58, 130)],
            fill="#497369",
        )
        d.rectangle((213, 47, 235, 74), fill="#a65c48")
        for y in (92, 102, 112):
            d.line((182, y, 231, y), fill=GOLD, width=2)
    elif item == "Spring water":
        d.rounded_rectangle(
            (119, 48, 183, 143), 15, fill="#a8ccce", outline=INK, width=3
        )
        d.rectangle((135, 28, 166, 53), fill="#a8ccce", outline=INK, width=2)
        d.rounded_rectangle((133, 22, 168, 34), 3, fill="#446c67")
        d.rectangle((120, 80, 182, 115), fill="#f8f0d9")
        d.text((151, 97), "SPRING", anchor="mm", font=font(13), fill=INK)
    elif item == "Salted almonds":
        d.polygon(
            [(94, 32), (208, 32), (201, 72), (210, 142), (91, 142), (100, 74)],
            fill="#aa6545",
            outline=INK,
            width=3,
        )
        d.rectangle((96, 37, 206, 45), fill="#dab483")
        d.ellipse((112, 62, 193, 120), fill="#f1dcb4")
        d.text((152, 91), "ALMONDS", anchor="mm", font=font(13), fill=INK)
    elif item == "Bath towel":
        for x, y in ((62, 104), (72, 82), (67, 60)):
            d.rounded_rectangle(
                (x, y, x + 161, y + 34), 14, fill="#fff9e9", outline="#8b9887", width=2
            )
            d.line((x + 22, y + 8, x + 22, y + 26), fill="#789580", width=4)
    elif item == "Hair dryer":
        d.polygon(
            [(99, 51), (194, 56), (219, 48), (219, 91), (191, 84), (99, 95)],
            fill="#435953",
            outline=INK,
            width=3,
        )
        d.ellipse((85, 50, 125, 96), fill="#556d63", outline=INK, width=3)
        d.polygon(
            [(130, 88), (160, 86), (145, 138), (121, 134)],
            fill="#435953",
            outline=INK,
            width=3,
        )
        d.arc((92, 110, 134, 155), 0, 155, fill=INK, width=3)
    else:  # The suitcase at checkout.
        d.rounded_rectangle((120, 40, 179, 72), 9, outline=INK, width=6)
        d.rounded_rectangle(
            (64, 59, 236, 142), 13, fill="#8c563a", outline=INK, width=3
        )
        for x in (92, 197):
            d.rectangle((x, 60, x + 9, 140), fill="#cfac72")
    return pic


def render_room(rate, order, choices):
    count = len(choices)
    done = count == len(order)
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, WIDTH, 59), fill=INK)
    d.text((22, 12), "Hotel Linden", font=font(28, True), fill=PAPER)
    d.text((877, 29), "GUEST DEPARTURE", anchor="rm", font=font(14), fill="#ebd7ae")
    item = "Suitcase" if done else order[count]
    image.paste(illustration(item), (22, 77))
    d.text(
        (22, 264),
        item if not done else "Suitcase closed",
        font=font(28, True),
        fill=INK,
    )
    if not done:
        tag = ITEMS[item]
        d.rounded_rectangle((22, 311, 175, 340), 4, fill=TAG_COLORS[tag])
        d.text((98, 325), tag, anchor="mm", font=font(16), fill="white")
    d.line((350, 77, 350, 344), fill="#c7bdab")
    d.text((377, 74), "Departure card", font=font(28, True), fill=INK)
    rate_label = "Standard stay" if rate == "standard" else "Pantry included"
    d.rounded_rectangle((378, 119, 550, 148), 4, fill=RATE_COLORS[rate])
    d.text((464, 133), rate_label, anchor="mm", font=font(16), fill="white")
    rules = (
        ("Guest gift", "Yours to take home."),
        (
            "Pantry",
            "Charged if taken." if rate == "standard" else "Yours to take home.",
        ),
        ("Room property", "Leave in the room."),
    )
    for row, (tag, rule) in enumerate(rules):
        y = 179 + row * 47
        d.ellipse((378, y + 5, 390, y + 17), fill=TAG_COLORS[tag])
        d.text((401, y), tag, font=font(17), fill=INK)
        d.text((565, y), rule, font=font(17), fill=INK)
    d.text(
        (378, 318),
        "Pack everything you can take home for free.",
        font=font(17, True),
        fill=INK,
    )
    d.line((22, 359, 878, 359), fill=GOLD)
    d.text(
        (22, 368),
        f"Packing record   {count} / {len(order)}",
        font=font(16, True),
        fill=INK,
    )
    for i, name in enumerate(order):
        x = 22 + 144 * i
        d.text((x, 400), name, font=font(15), fill=INK)
        status = ("Packed" if choices[i] else "Left in room") if i < count else "—"
        d.text((x, 424), status, font=font(14), fill="#49705b" if i < count else GOLD)
    return np.asarray(image)
