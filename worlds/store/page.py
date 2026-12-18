"""Draw the store's pages: search results, a product page, the cart and the receipt."""

import colorsys
from math import cos, pi, sin

from PIL import Image, ImageDraw

from worlds.fonts import sans

WIDTH, HEIGHT = 1024, 768
INK, SOFT, LINE, PAPER = "#16181d", "#5d6470", "#dfe2e7", "#ffffff"
NAVY, GOLD, LINK, GREEN, RED = "#17233b", "#f2a31b", "#1f5fbf", "#1c7c43", "#b3261e"
COLS, CARD_W, CARD_H = 3, 310, 286


QUOTES = (
    "Stopped working after a month and the seller never replied.",
    "Fine for the price, though it feels cheaper than the photos.",
    "Does what it says. Arrived well packed and works as described.",
    "Excellent. I have used it every day and would buy it again.",
)


def money(amount):
    return "Free" if amount == 0 else f"${amount:.2f}"


def title(item, state, option=None):
    name = f"{item['brand']} {state['noun'].title()}"
    if option is None:
        return name
    return f"{name}, {item['options'][option][0]:g} {state['goods'][1]}"


def star(d, x, y, r, fill):
    points = [
        (x + (r if k % 2 == 0 else r * 0.45) * sin(k * pi / 5),
         y - (r if k % 2 == 0 else r * 0.45) * cos(k * pi / 5))
        for k in range(10)
    ]  # fmt: skip
    d.polygon(points, fill=fill)


def stars(image, x, y, rating, r=9):
    """Five stars filled to the rating; returns where the row ends."""
    d = ImageDraw.Draw(image)
    for k in range(5):
        star(d, x + r + k * (2 * r + 3), y, r, "#d3d6db")
    width = 5 * (2 * r + 3)
    top = Image.new("RGBA", (width, 2 * r + 2), (0, 0, 0, 0))
    t = ImageDraw.Draw(top)
    for k in range(5):
        star(t, r + k * (2 * r + 3), r + 1, r, GOLD)
    whole, part = divmod(rating, 1)
    cut = round(whole * (2 * r + 3) + part * 2 * r)
    image.paste(
        top.crop((0, 0, cut, 2 * r + 2)),
        (x, y - r - 1),
        top.crop((0, 0, cut, 2 * r + 2)),
    )
    return x + width


def shade(hue, light, colour):
    red, green, blue = (round(255 * c) for c in colorsys.hls_to_rgb(hue, light, colour))
    return f"#{red:02x}{green:02x}{blue:02x}"


def picture(d, box, noun, tint):
    """A plain product shot: the item in its colour on a pale backdrop."""
    x0, y0, x1, y1 = box
    hue = (tint % 360) / 360
    body = shade(hue, 0.5, 0.45)
    dark = shade(hue, 0.3, 0.4)
    d.rounded_rectangle(box, 8, fill="#f1f3f6")
    cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, min(x1 - x0, y1 - y0) / 2 * 0.72
    d.ellipse((cx - s, cy + s * 0.82, cx + s, cy + s * 1.02), fill="#e1e4e9")

    def r(a, b, c, e, **kw):
        d.rounded_rectangle((cx + a * s, cy + b * s, cx + c * s, cy + e * s), **kw)

    if noun == "electric kettle":
        d.arc(
            (cx + 0.2 * s, cy - 0.5 * s, cx + 0.95 * s, cy + 0.5 * s),
            -90,
            90,
            dark,
            round(s * 0.13),
        )
        d.polygon(
            [
                (cx - 0.5 * s, cy - 0.45 * s),
                (cx - 0.9 * s, cy - 0.6 * s),
                (cx - 0.5 * s, cy - 0.1 * s),
            ],
            fill=body,
        )
        r(-0.55, -0.7, 0.45, 0.8, radius=round(s * 0.16), fill=body)
        r(-0.6, 0.72, 0.5, 0.92, radius=4, fill=dark)
        r(-0.25, -0.86, 0.15, -0.7, radius=4, fill=dark)
        r(-0.42, -0.3, -0.3, 0.5, radius=3, fill="#f1f3f6")
    elif noun == "backpack":
        d.arc(
            (cx - 0.3 * s, cy - 1.0 * s, cx + 0.3 * s, cy - 0.5 * s),
            180,
            360,
            dark,
            round(s * 0.1),
        )
        r(-0.62, -0.75, 0.62, 0.9, radius=round(s * 0.3), fill=body)
        r(-0.42, 0.05, 0.42, 0.7, radius=round(s * 0.12), fill=dark)
        d.line((cx - 0.5 * s, cy - 0.25 * s, cx + 0.5 * s, cy - 0.25 * s), "#f1f3f6", 3)
    elif noun == "wireless headphones":
        d.arc(
            (cx - 0.75 * s, cy - 0.85 * s, cx + 0.75 * s, cy + 0.65 * s),
            180,
            360,
            dark,
            round(s * 0.16),
        )
        r(-0.95, -0.2, -0.5, 0.75, radius=round(s * 0.18), fill=body)
        r(0.5, -0.2, 0.95, 0.75, radius=round(s * 0.18), fill=body)
    elif noun == "desk lamp":
        r(-0.6, 0.75, 0.4, 0.92, radius=6, fill=dark)
        d.line(
            (cx - 0.1 * s, cy + 0.75 * s, cx - 0.45 * s, cy - 0.1 * s),
            dark,
            round(s * 0.1),
        )
        d.line(
            (cx - 0.45 * s, cy - 0.1 * s, cx + 0.25 * s, cy - 0.6 * s),
            dark,
            round(s * 0.1),
        )
        d.polygon(
            [
                (cx + 0.05 * s, cy - 0.85 * s),
                (cx + 0.75 * s, cy - 0.5 * s),
                (cx + 0.55 * s, cy - 0.05 * s),
                (cx - 0.05 * s, cy - 0.45 * s),
            ],
            fill=body,
        )
    else:
        r(-0.45, -0.85, 0.45, 0.9, radius=round(s * 0.14), fill=body)
        for k in range(4):
            d.ellipse(
                (
                    cx - 0.3 * s + k * 0.18 * s,
                    cy - 0.68 * s,
                    cx - 0.2 * s + k * 0.18 * s,
                    cy - 0.58 * s,
                ),
                fill="#f1f3f6" if k < 3 else dark,
            )
        r(-0.12, 0.72, 0.12, 0.8, radius=2, fill=dark)


def header(d, state):
    d.rectangle((0, 0, WIDTH, 60), fill=NAVY)
    d.text((32, 30), "whimart", font=sans(26, True), fill="#ffffff", anchor="lm")
    d.rounded_rectangle((190, 13, 760, 47), 6, fill="#ffffff")
    d.text((204, 30), state["noun"], font=sans(16), fill=INK, anchor="lm")
    d.rounded_rectangle((716, 13, 760, 47), 6, fill=GOLD)
    d.ellipse((730, 21, 744, 35), outline=NAVY, width=2)
    d.line((742, 34, 748, 40), NAVY, 2)
    d.text(
        (992, 30),
        f"Cart ({len(state['cart'])})",
        font=sans(17, True),
        fill="#ffffff",
        anchor="rm",
    )


def button(d, box, label, fill=GOLD, ink=INK):
    d.rounded_rectangle(box, 8, fill=fill)
    centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    d.text(centre, label, font=sans(17, True), fill=ink, anchor="mm")


def results(image, d, state):
    d.text(
        (32, 86),
        f'{len(state["listings"])} results for "{state["noun"]}"',
        font=sans(16),
        fill=SOFT,
        anchor="lm",
    )
    by = "Price: low to high" if state["sorted"] else "Featured"
    d.rounded_rectangle((770, 70, 992, 102), 6, outline=LINE, fill=PAPER)
    d.text((782, 86), f"Sort: {by}", font=sans(15), fill=INK, anchor="lm")
    for slot, index in enumerate(state["shown"]):
        item = state["listings"][index]
        x = 32 + (slot % COLS) * (CARD_W + 15)
        y = 114 + (slot // COLS) * (CARD_H + 14)
        d.rounded_rectangle(
            (x, y, x + CARD_W, y + CARD_H), 10, fill=PAPER, outline=LINE
        )
        picture(
            d, (x + 12, y + 12, x + CARD_W - 12, y + 148), state["noun"], item["tint"]
        )
        if item["sponsored"]:
            d.text((x + 20, y + 26), "Sponsored", font=sans(12), fill=SOFT, anchor="lm")
        d.text(
            (x + 14, y + 168),
            title(item, state),
            font=sans(16, True),
            fill=LINK,
            anchor="lm",
        )
        end = stars(image, x + 14, y + 196, item["stars"])
        d.text(
            (end + 6, y + 196),
            f"({item['reviews']:,})",
            font=sans(14),
            fill=SOFT,
            anchor="lm",
        )
        d.text(
            (x + 14, y + 232),
            f"From ${item['options'][0][1]:.2f}",
            font=sans(22, True),
            fill=INK,
            anchor="lm",
        )
        note, ink = ("+ delivery", SOFT) if item["stock"] else ("Out of stock", RED)
        d.text((x + 14, y + 262), note, font=sans(13), fill=ink, anchor="lm")
    d.text(
        (WIDTH / 2, 742),
        f"Page {state['page'] + 1} of {state['pages']}",
        font=sans(15),
        fill=INK,
        anchor="mm",
    )
    d.text(
        (380, 742),
        "‹ Previous",
        font=sans(15),
        fill=LINK if state["page"] else "#b3b8c1",
        anchor="mm",
    )
    last = state["page"] == state["pages"] - 1
    d.text(
        (644, 742),
        "Next ›",
        font=sans(15),
        fill="#b3b8c1" if last else LINK,
        anchor="mm",
    )


def product(image, d, state):
    item = state["listings"][state["viewing"]]
    spec, unit, _, feature = state["goods"]
    size, price = item["options"][state["option"]]
    d.text((32, 84), "‹ Back to results", font=sans(15), fill=LINK, anchor="lm")
    d.rounded_rectangle((32, 104, 420, 404), 10, fill=PAPER, outline=LINE)
    picture(d, (44, 116, 408, 392), state["noun"], item["tint"])
    d.text((32, 436), "Customer reviews", font=sans(19, True), fill=INK, anchor="lm")
    end = stars(image, 32, 468, item["stars"], 11)
    d.text(
        (end + 8, 468),
        f"{item['stars']:.1f} out of 5",
        font=sans(16, True),
        fill=INK,
        anchor="lm",
    )
    d.text(
        (32, 498), f"{item['reviews']:,} ratings", font=sans(14), fill=SOFT, anchor="lm"
    )
    lean = (item["stars"] - 1) / 4
    shares = [lean ** (k - 1) * (1 - lean * 0.6) ** (5 - k) + 0.02 for k in range(1, 6)]
    for row, k in enumerate(range(5, 0, -1)):
        y = 526 + row * 26
        share = shares[k - 1] / sum(shares)
        d.text((32, y), f"{k} star", font=sans(13), fill=LINK, anchor="lm")
        d.rounded_rectangle((88, y - 8, 348, y + 8), 4, fill="#eceef1")
        d.rounded_rectangle(
            (88, y - 8, 88 + max(8, round(260 * share)), y + 8), 4, fill=GOLD
        )
        d.text((360, y), f"{share:.0%}", font=sans(13), fill=SOFT, anchor="lm")

    quote = QUOTES[min(int((item["stars"] - 3) * 2), 3)]
    d.text((32, 680), "Top review", font=sans(14, True), fill=INK, anchor="lm")
    stars(image, 128, 680, round(item["stars"]), 7)
    d.text((32, 708), f"\u201c{quote}\u201d", font=sans(14), fill=SOFT, anchor="lm")

    x = 452
    d.text((x, 122), title(item, state), font=sans(25, True), fill=INK, anchor="lm")
    d.text((x, 154), f"by {item['brand']}", font=sans(14), fill=SOFT, anchor="lm")
    end = stars(image, x, 184, item["stars"])
    d.text(
        (end + 8, 184),
        f"{item['stars']:.1f}  ({item['reviews']:,} ratings)",
        font=sans(14),
        fill=LINK,
        anchor="lm",
    )
    d.line((x, 206, 992, 206), LINE)
    d.text((x, 232), f"${price:.2f}", font=sans(30, True), fill=INK, anchor="lm")
    stock = ("In stock", GREEN) if item["stock"] else ("Out of stock", RED)
    d.text((x + 150, 234), stock[0], font=sans(16, True), fill=stock[1], anchor="lm")
    d.text((x, 270), f"{spec.title()}:", font=sans(14, True), fill=INK, anchor="lm")
    for k, (each, cost) in enumerate(item["options"]):
        left = x + 110 + k * 144
        on = k == state["option"]
        d.rounded_rectangle(
            (left, 254, left + 134, 304),
            8,
            fill="#fff7e6" if on else PAPER,
            outline=GOLD if on else LINE,
            width=2 if on else 1,
        )
        d.text(
            (left + 67, 270),
            f"{each:g} {unit}",
            font=sans(14, True),
            fill=INK,
            anchor="mm",
        )
        d.text((left + 67, 290), f"${cost:.2f}", font=sans(13), fill=SOFT, anchor="mm")
    rows = [
        (spec.title(), f"{size:g} {unit}"),
        (
            feature.removeprefix("a ")[0].upper() + feature.removeprefix("a ")[1:],
            "Yes" if item["feature"] else "No",
        ),
        ("Brand", item["brand"]),
    ]
    for k, (name, value) in enumerate(rows):
        y = 332 + k * 27
        d.text((x, y), name, font=sans(15, True), fill=INK, anchor="lm")
        d.text((x + 210, y), value, font=sans(15), fill=INK, anchor="lm")
    d.rounded_rectangle((x, 414, 992, 560), 10, fill="#f6f7f9", outline=LINE)
    d.text((x + 16, 438), "Delivery", font=sans(16, True), fill=INK, anchor="lm")
    for k, speed in enumerate(("standard", "express")):
        cost, days = item[speed]
        y = 470 + k * 28
        d.text((x + 16, y), f"{speed.title()}", font=sans(15), fill=INK, anchor="lm")
        d.text((x + 130, y), money(cost), font=sans(15, True), fill=INK, anchor="lm")
        d.text(
            (x + 220, y),
            f"arrives in {days} day{'s' * (days > 1)}",
            font=sans(15),
            fill=INK,
            anchor="lm",
        )
    if item["free_over"]:
        note = f"Free standard delivery on orders over ${item['free_over']:.0f}"
        d.text((x + 16, 534), note, font=sans(14), fill=GREEN, anchor="lm")
    live = item["stock"]
    button(
        d,
        (x, 584, 992, 632),
        "Add to cart",
        GOLD if live else "#e3e5e9",
        INK if live else "#9aa0aa",
    )
    count = sum(index == state["viewing"] for index, _ in state["cart"])
    if count:
        d.text(
            (x, 656),
            f"{count} in your cart",
            font=sans(15, True),
            fill=GREEN,
            anchor="lm",
        )


def lines(d, state, y):
    for place, (index, option) in enumerate(state["cart"], 1):
        item = state["listings"][index]
        d.rounded_rectangle((32, y, 640, y + 96), 10, fill=PAPER, outline=LINE)
        picture(d, (44, y + 10, 124, y + 86), state["noun"], item["tint"])
        d.text(
            (140, y + 28),
            f"{place}. {title(item, state, option)}",
            font=sans(17, True),
            fill=INK,
            anchor="lm",
        )
        d.text(
            (140, y + 58),
            f"${item['options'][option][1]:.2f}",
            font=sans(17),
            fill=INK,
            anchor="lm",
        )
        if state["screen"] == "cart":
            d.text((624, y + 58), "Remove", font=sans(14), fill=LINK, anchor="rm")
        y += 108
    return y


def summary(d, state, y):
    subtotal, cost, total, days = state["bill"]
    d.rounded_rectangle((672, y, 992, y + 250), 10, fill=PAPER, outline=LINE)
    d.text((690, y + 28), "Order summary", font=sans(18, True), fill=INK, anchor="lm")
    for k, (name, value) in enumerate(
        (("Items", f"${subtotal:.2f}"), ("Delivery", money(cost)))
    ):
        d.text((690, y + 66 + k * 28), name, font=sans(15), fill=INK, anchor="lm")
        d.text((974, y + 66 + k * 28), value, font=sans(15), fill=INK, anchor="rm")
    d.line((690, y + 114, 974, y + 114), LINE)
    d.text((690, y + 138), "Total", font=sans(18, True), fill=INK, anchor="lm")
    d.text((974, y + 138), f"${total:.2f}", font=sans(18, True), fill=INK, anchor="rm")
    d.text(
        (690, y + 168),
        f"Arrives within {days} day{'s' * (days != 1)}",
        font=sans(14),
        fill=SOFT,
        anchor="lm",
    )
    if state["screen"] == "cart":
        button(d, (690, y + 190, 974, y + 234), "Place order")


def cart(d, state):
    d.text((32, 84), "‹ Back to results", font=sans(15), fill=LINK, anchor="lm")
    count = len(state["cart"])
    d.text(
        (32, 124),
        f"Your cart ({count} item{'s' * (count != 1)})",
        font=sans(24, True),
        fill=INK,
        anchor="lm",
    )
    if not count:
        d.text((32, 176), "Your cart is empty.", font=sans(17), fill=SOFT, anchor="lm")
        return
    y = lines(d, state, 152) + 6
    d.text((32, y + 12), "Delivery", font=sans(18, True), fill=INK, anchor="lm")
    for k, speed in enumerate(("standard", "express")):
        items = [state["listings"][i] for i, _ in state["cart"]]
        subtotal = state["bill"][0]
        cost = sum(
            0.0
            if speed == "standard" and i["free_over"] and subtotal >= i["free_over"]
            else i[speed][0]
            for i in items
        )
        days = max(i[speed][1] for i in items)
        top = y + 36 + k * 46
        on = state["speed"] == speed
        d.rounded_rectangle(
            (32, top, 640, top + 38),
            8,
            fill="#fff7e6" if on else PAPER,
            outline=GOLD if on else LINE,
        )
        d.ellipse((46, top + 11, 62, top + 27), outline=INK, width=2)
        if on:
            d.ellipse((50, top + 15, 58, top + 23), fill=INK)
        d.text(
            (76, top + 19), speed.title(), font=sans(15, True), fill=INK, anchor="lm"
        )
        d.text((230, top + 19), money(cost), font=sans(15), fill=INK, anchor="lm")
        d.text(
            (340, top + 19),
            f"arrives within {days} day{'s' * (days != 1)}",
            font=sans(15),
            fill=INK,
            anchor="lm",
        )
    summary(d, state, 152)


def done(d, state):
    if not state["cart"] or state["reason"] == "no order placed":
        d.text(
            (32, 124),
            "Your session timed out",
            font=sans(24, True),
            fill=INK,
            anchor="lm",
        )
        d.text((32, 164), "No order was placed.", font=sans(17), fill=SOFT, anchor="lm")
        return
    d.ellipse((32, 104, 72, 144), fill=GREEN)
    d.line((43, 125, 50, 133, 62, 116), "#ffffff", 4)
    d.text(
        (88, 124),
        "Order placed. Thank you!",
        font=sans(24, True),
        fill=INK,
        anchor="lm",
    )
    lines(d, state, 166)
    summary(d, state, 166)


def draw(state):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#f3f4f6")
    d = ImageDraw.Draw(image)
    header(d, state)
    if state["screen"] == "results":
        results(image, d, state)
    elif state["screen"] == "product":
        product(image, d, state)
    elif state["screen"] == "cart":
        cart(d, state)
    else:
        done(d, state)
    return image
