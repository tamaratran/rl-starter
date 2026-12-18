"""Render the current item, the room's posted terms and the packing record."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from worlds.fonts import typeface

WIDTH, HEIGHT = 900, 460
ITEMS = {
    "Wrapped soap": "Guest gift",
    "Hotel postcard": "Guest gift",
    "Paper slippers": "Guest gift",
    "Espresso pods": "Guest gift",
    "Spring water": "Pantry",
    "Salted almonds": "Pantry",
    "Artisan chocolate": "Pantry",
    "Linen tote bag": "Pantry",
    "Bath towel": "Room property",
    "Hair dryer": "Room property",
    "Waffle bathrobe": "Room property",
    "Compact umbrella": "Room property",
}
ITEM_LOCATIONS = {
    "Wrapped soap": "Bathroom vanity",
    "Hotel postcard": "Writing desk",
    "Paper slippers": "Closet shelf",
    "Espresso pods": "Coffee nook",
    "Spring water": "Side table",
    "Salted almonds": "Side table",
    "Artisan chocolate": "Bedside tray",
    "Linen tote bag": "Closet hook",
    "Bath towel": "Bathroom rack",
    "Hair dryer": "Bathroom vanity",
    "Waffle bathrobe": "Closet hook",
    "Compact umbrella": "Entry rack",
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
MUTED = "#6a6e66"


def font(size, serif=False):
    return typeface("DejaVuSerif.ttf" if serif else "DejaVuSans.ttf", size)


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
    elif item == "Paper slippers":
        for x0 in (74, 164):
            d.rounded_rectangle(
                (x0, 38, x0 + 62, 140), 26, fill="#f7f2e4", outline=INK, width=2
            )
            d.arc((x0 + 4, 52, x0 + 58, 102), 180, 360, fill="#c4b89d", width=3)
            d.rounded_rectangle(
                (x0 + 6, 62, x0 + 56, 94), 10, fill="#e7dec8", outline=INK, width=2
            )
    elif item == "Espresso pods":
        for idx, col in enumerate(("#5a3727", "#8c5c3a", "#3d2b24")):
            x = 88 + idx * 44
            d.polygon(
                [(x, 128), (x + 8, 72), (x + 30, 72), (x + 38, 128)],
                fill=col,
                outline=INK,
            )
            d.rectangle((x - 3, 124, x + 41, 132), fill=GOLD, outline=INK)
    elif item == "Linen tote bag":
        d.arc((114, 32, 188, 92), 180, 360, fill="#8b7d66", width=5)
        d.rounded_rectangle((84, 62, 218, 142), 8, fill="#dfd3bc", outline=INK, width=2)
        d.text((151, 102), "LINDEN", anchor="mm", font=font(15, True), fill="#5b6d61")
    elif item == "Compact umbrella":
        d.rounded_rectangle(
            (66, 76, 224, 118), 16, fill="#354a54", outline=INK, width=2
        )
        d.line((224, 97, 250, 97), fill="#7b878c", width=5)
        d.arc((236, 94, 258, 122), 270, 90, fill="#5d4636", width=5)
        d.rectangle((116, 77, 130, 117), fill=GOLD)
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
    elif item == "Artisan chocolate":
        d.rounded_rectangle((62, 56, 240, 134), 8, fill="#5a3629", outline=INK, width=3)
        d.rectangle((65, 59, 108, 131), fill="#d7b675")
        d.rectangle((116, 66, 228, 124), fill="#7b4a36", outline="#d7b675", width=2)
        d.text((172, 95), "CACAO 72%", anchor="mm", font=font(14, True), fill=PAPER)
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
    elif item == "Waffle bathrobe":
        d.polygon(
            [
                (118, 30),
                (184, 30),
                (224, 62),
                (206, 92),
                (186, 78),
                (194, 144),
                (108, 144),
                (116, 78),
                (96, 92),
                (78, 62),
            ],
            fill="#f7f2e4",
            outline=INK,
            width=2,
        )
        d.line((151, 32, 151, 144), fill="#b9ae95", width=2)
        d.rectangle((112, 92, 190, 102), fill="#d7ccb3", outline=INK, width=1)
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
        font=font(26, True),
        fill=INK,
    )
    if not done:
        # Show neutral room context rather than leaking the item's billing category.
        d.text((22, 304), ITEM_LOCATIONS[item], font=font(14), fill=MUTED)
    d.line((350, 77, 350, 344), fill="#c7bdab")
    d.text((377, 74), "Departure card", font=font(28, True), fill=INK)
    rate_label = "Standard stay" if rate == "standard" else "Pantry included"
    d.rounded_rectangle((378, 119, 550, 148), 4, fill=RATE_COLORS[rate])
    d.text((464, 133), rate_label, anchor="mm", font=font(16), fill="white")
    rules = (
        ("Complimentary", "Bath toiletries, stationery, paper slippers & coffee pods."),
        (
            "Pantry & boutique",
            "Bottled drinks, snacks & branded bags — charged."
            if rate == "standard"
            else "Bottled drinks, snacks & branded bags — free.",
        ),
        ("Room property", "Linens, robes, loaner umbrellas & appliances — leave."),
    )
    for row, (tag, rule) in enumerate(rules):
        y = 179 + row * 47
        d.text((378, y), tag, font=font(15, True), fill=INK)
        d.text((528, y + 1), rule, font=font(13), fill=INK)
    d.text(
        (378, 318),
        "Pack everything you can take home for free.",
        font=font(16, True),
        fill=INK,
    )
    d.line((22, 352, 878, 352), fill=GOLD)
    d.text(
        (22, 358),
        f"Packing record   {count} / {len(order)}",
        font=font(14, True),
        fill=INK,
    )
    cols = 6
    col_w = 143
    for i, name in enumerate(order):
        r, c = divmod(i, cols)
        x = 22 + col_w * c
        y = 382 + r * 38
        d.text((x, y), name, font=font(12), fill=INK)
        status = ("Packed" if choices[i] else "Left") if i < count else "—"
        d.text(
            (x, y + 16), status, font=font(11), fill="#49705b" if i < count else GOLD
        )
    return np.asarray(image)
