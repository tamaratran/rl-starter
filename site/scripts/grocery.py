"""Build the wide preview from Grocery's first shop and the original Concert figures."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.fonts import sans
from worlds.grocery3d import HAIR, SKIN, TOPS, Grocery3D
from worlds.grocery3d import scene as shop

OUT = Path(__file__).resolve().parents[1] / "public/rl/scenes"


def paint(fill):
    return fill if isinstance(fill, str) else "#" + bytes(map(int, fill[:3])).hex()


def darker(color, by):
    red, green, blue = (int(paint(color)[k : k + 2], 16) for k in (1, 3, 5))
    return tuple(int(v * by) for v in (red, green, blue))


def person(found, world, unit, at, who, base=0.0, way=1):
    """A modelled person standing at `at`, facing `way` along y, for the worlds that paint theirs flat.

    `who` is what the environment deals: height, build, top, legs, shoes, skin, hair, style,
    hood and pose. Faces and the cut of clothes are dealt here, from the spot, the same every time.
    """
    x, y = float(at[0]), float(at[1])
    tall, sw = float(who["height"]), float(who["build"])
    top, skin, hair = paint(who["top"]), paint(who["skin"]), paint(who["hair"])

    def part(kind, color, **more):
        found.append({"kind": kind, "color": color, "skin": "paint", "added": True} | more)

    def spot(a, ahead, up):
        return world(x + a * way, y + ahead * way, base + up)

    def r(*sizes):
        return [round(v * unit, 1) for v in sizes]

    def limb(color, a, b, radius):
        part("rod", color, a=spot(*a), b=spot(*b), radius=round(radius * unit, 1))

    def ball(color, middle, across, high, deep_):
        part("egg", color, middle=spot(*middle), radii=r(across, high, deep_))

    legs, shoes, dark = paint(who["legs"]), paint(who["shoes"]), paint(darker(who["top"], 0.72))
    hip, shoulder, crown, pose = 0.47 * tall, 0.8 * tall, tall, who["pose"]
    # the environment deals no face or cut of clothes, so the page deals each person their own, the same every time
    deal = np.random.default_rng([int(x * 1000), int(y * 1000), 7])
    wear = "hoodie" if who["hood"] else str(deal.choice(["tee", "tee", "jacket", "stripes", "long", "vest"]))
    below = str(deal.choice(["trousers", "trousers", "trousers", "shorts", "skirt"]))
    other = paint(deal.choice(["#f2efe8", "#1c1c22", "#d9d2c0", "#8a8f9a", "#f4c542", "#c9463d"]))
    bare = wear in ("tee", "vest")
    for s in (-1, 1):  # thigh, shin, and a shoe with a sole
        foot = s * sw * 0.45
        limb(
            legs if below != "skirt" else skin,
            (foot, 0, hip),
            (foot, 0.01, 0.27 * tall),
            0.08 if below != "skirt" else 0.06,
        )
        limb(
            legs if below == "trousers" else skin,
            (foot, 0.01, 0.27 * tall),
            (foot, 0, 0.09),
            0.062 if below == "trousers" else 0.05,
        )
        if below != "trousers":  # socks
            limb(other, (foot, 0.005, 0.17), (foot, 0, 0.09), 0.053)
        ball(shoes, (foot, 0.05, 0.05), 0.058, 0.05, 0.135)
        ball("#101012", (foot, 0.05, 0.018), 0.06, 0.018, 0.14)
    ball(legs, (0, 0, hip + 0.02), sw * 0.86, 0.1, 0.125)
    if below == "skirt":
        ball(legs, (0, 0, hip - 0.1), sw * 1.05, 0.2, 0.17)
    # chest and shoulders in the colour the environment deals, cut as this person's own top
    ball(top, (0, 0, 0.655 * tall), sw * 0.95, 0.2 * tall, 0.135)
    limb(top, (-sw * 0.82, 0, shoulder - 0.02), (sw * 0.82, 0, shoulder - 0.02), 0.075)
    ball(skin, (0, 0.045, 0.835 * tall), 0.045, 0.03, 0.03)
    if wear in ("hoodie", "long"):  # a darker hem
        ball(dark, (0, 0, hip + 0.085), sw * 0.9, 0.035, 0.13)
    if wear == "hoodie":  # a hood on the back, a pocket and two cords on the front
        ball(paint(darker(who["top"], 0.84)), (0, -0.09, 0.815 * tall), 0.115, 0.075, 0.065)
        ball(dark, (0, 0.105, 0.56 * tall), sw * 0.5, 0.05, 0.03)
        for s in (-1, 1):
            limb(other, (s * 0.025, 0.12, 0.79 * tall), (s * 0.03, 0.135, 0.7 * tall), 0.005)
    if wear == "jacket":  # worn open over a shirt, with a collar
        ball(other, (0, 0.03, 0.66 * tall), sw * 0.42, 0.19 * tall, 0.118)
        for s in (-1, 1):
            limb(dark, (s * 0.03, 0.06, 0.845 * tall), (s * 0.085, 0.03, 0.815 * tall), 0.016)
    if wear == "stripes":
        for up_ in (0.56, 0.62, 0.68, 0.74):
            wide_ = (1 - ((up_ - 0.655) / 0.2) ** 2) ** 0.5
            ball(other, (0, 0, up_ * tall), sw * 0.96 * wide_, 0.014, 0.137 * wide_)
    if wear == "tee":  # something printed on the chest
        ball(other, (0, 0.118, 0.7 * tall), 0.06, 0.05, 0.014)
    for s in (-1, 1):  # upper arm, elbow, forearm, cuff, and a hand with a thumb
        if pose == "push":  # both hands on a trolley's handle
            wrist = (s * 0.2, 0.26, 1.04)
            elbow, tip = (s * (sw + 0.05), 0.07, 0.66 * tall), (0, 0.03, 0)
        elif pose == "carry" and s == 1:
            wrist = (0.45, 0, 0.36 * tall + 0.46)
            elbow, tip = (sw + 0.09, -0.04, 0.69 * tall), (0.03, 0, -0.07)
        else:
            wrist = (s * (sw + 0.045), 0.05, 0.47 * tall)
            elbow, tip = (s * (sw + 0.055), -0.02, 0.63 * tall), (0, 0.01, -0.075)
        root = (s * sw * 0.92, 0, shoulder - 0.02)
        if wear == "vest":
            limb(skin, root, elbow, 0.042)
        elif wear == "tee":  # a sleeve to halfway down the upper arm
            half = tuple((a + b) / 2 for a, b in zip(root, elbow))
            limb(top, root, half, 0.054)
            limb(skin, half, elbow, 0.04)
        else:
            limb(top, root, elbow, 0.052)
        limb(skin if bare else top, elbow, wrist, 0.036 if bare else 0.043)
        if not bare:
            ball(dark, wrist, 0.046, 0.02, 0.046)
        elif deal.random() < 0.3:  # a wristband or a watch
            ball(other, wrist, 0.04, 0.014, 0.04)
        palm = tuple(a + b * 0.55 for a, b in zip(wrist, tip))
        ball(skin, palm, 0.04, 0.05, 0.022)
        ball(skin, tuple(a + b * 1.25 for a, b in zip(wrist, tip)), 0.034, 0.04, 0.016)  # fingers
        limb(skin, palm, (palm[0] - s * 0.045, palm[1] + 0.02, palm[2] + tip[2] * 0.3), 0.012)  # thumb
    # a head with this person's own face: its width, ears, eyes, brows, nose, mouth, and for some glasses or a beard
    broad, jaw = deal.uniform(0.084, 0.096), deal.uniform(0.0, 0.02)
    apart, eye = deal.uniform(0.029, 0.039), deal.uniform(0.75, 1.25)
    iris = paint(deal.choice(["#17120f", "#3a2a1c", "#2f4a63", "#3f5a3a"]))
    brow, slant = deal.uniform(0.004, 0.0075), deal.uniform(-0.006, 0.002)
    nose, mouth = deal.uniform(0.7, 1.4), str(deal.choice(["shut", "shut", "smile", "smile", "shut"]))
    limb(skin, (0, 0, 0.82 * tall), (0, 0, 0.88 * tall), 0.045)
    ball(skin, (0, 0, crown - 0.115), broad, 0.115, 0.1)
    ball(skin, (0, 0.012, crown - 0.165), broad * 0.78 + jaw, 0.06, 0.082)
    shadow, lips = paint(darker(who["skin"], 0.82)), paint(darker(who["skin"], 0.6))
    for s in (-1, 1):
        ball(skin, (s * broad, -0.005, crown - 0.125), 0.014, 0.028, 0.018)
        ball("#f4f1ea", (s * apart, 0.087, crown - 0.108), 0.014 * eye, 0.009 * eye, 0.008)
        ball(iris, (s * apart, 0.092, crown - 0.108), 0.007 * eye, 0.007 * eye, 0.005)
        limb(
            hair,
            (s * (apart - 0.016), 0.094, crown - 0.088 - slant),
            (s * (apart + 0.018), 0.086, crown - 0.086 + slant),
            brow,
        )
    ball(shadow, (0, 0.1, crown - 0.132), 0.013 * nose, 0.022, 0.014 * nose)
    if mouth == "smile":
        limb(lips, (-0.024, 0.085, crown - 0.162), (0, 0.093, crown - 0.172), 0.005)
        limb(lips, (0.024, 0.085, crown - 0.162), (0, 0.093, crown - 0.172), 0.005)
    else:
        ball(lips, (0, 0.089, crown - 0.168), deal.uniform(0.018, 0.03), 0.006, 0.008)
    extra = deal.random()
    if extra < 0.16:  # glasses: two rims and a bridge
        for s in (-1, 1):
            ball("#15151a", (s * apart, 0.083, crown - 0.108), 0.023, 0.018, 0.006)
            ball("#cfe0ea", (s * apart, 0.087, crown - 0.108), 0.018, 0.013, 0.005)
            ball(iris, (s * apart, 0.092, crown - 0.108), 0.007, 0.007, 0.003)
            limb("#15151a", (s * (apart + 0.02), 0.08, crown - 0.106), (s * broad, 0.0, crown - 0.11), 0.004)
        limb("#15151a", (-0.012, 0.094, crown - 0.106), (0.012, 0.094, crown - 0.106), 0.004)
    elif extra < 0.32 and who["style"] != "long":  # a beard, or only a moustache
        if deal.random() < 0.7:
            ball(hair, (0, 0.03, crown - 0.195), broad * 0.74 + jaw, 0.045, 0.07)
        limb(hair, (-0.02, 0.092, crown - 0.155), (0.02, 0.092, crown - 0.155), 0.006)
    style = who["style"]
    ball(hair, (0, -0.022, crown - 0.068), 0.095, 0.095, 0.098)
    if style in ("long", "tail"):
        limb(hair, (0, -0.09, 0.76 * tall), (0, -0.09, crown - 0.12), 0.09 if style == "long" else 0.03)
    if style == "bun":
        ball(hair, (0, -0.02, crown + 0.02), 0.045, 0.045, 0.045)


def grocery_stock(folder):
    """Draw reusable rows of packages for the page's perimeter shelving and checkout racks."""
    products = {
        "Pantry": [("OATS", "#d98e2a"), ("RICE", "#288683"), ("FLAKES", "#b63e30"), ("MUESLI", "#475c84")],
        "Drinks": [("LIME", "#49854c"), ("ORANGE", "#e68c24"), ("BERRY", "#953860"), ("APPLE", "#7e9b36")],
        "Snacks": [("NUTS", "#ba522e"), ("CHIPS", "#de9735"), ("CRISPS", "#266e85"), ("COCOA", "#733937")],
    }
    for section, items in products.items():
        header = Image.new("RGB", (800, 120), "#185341")
        ImageDraw.Draw(header).text((400, 58), section, font=sans(72, True), fill="#fff9e5", anchor="mm")
        header.save(folder / f"{section}.webp", quality=94)
        row = Image.new("RGBA", (1440, 196))
        pen = ImageDraw.Draw(row)
        for i in range(12):
            label, color = items[i // 3]
            x = 60 + i * 120
            top = (9, 22, 3, 16)[i // 3]
            if section == "Drinks":
                pen.rounded_rectangle((x - 22, top, x + 22, top + 28), 4, "#e9e0cf")
                top += 21
            pen.rounded_rectangle((x - 57, top, x + 57, 195), 19 if section == "Drinks" else 4, color)
            pen.rectangle((x - 55, top + 16, x + 55, top + 21), "#facb65")
            pen.text((x, top + 47), label, fill="white", font=sans(21, True), anchor="mm")
            pen.ellipse((x - 34, top + 72, x + 34, top + 140), "#fff0c6")
            for dx, dy in ((-12, 4), (10, 8), (3, -10)):
                pen.ellipse((x + dx - 12, top + 94 + dy, x + dx + 12, top + 118 + dy), color)
            pen.rectangle((x - 51, top + 12, x - 46, 188), tuple(darker(color, 0.82)))
            pen.rectangle((x + 43, top + 12, x + 53, 191), tuple(darker(color, 0.64)))
            pen.rectangle((x - 56, 186, x + 56, 195), tuple(darker(color, 0.7)))
        row.save(folder / f"{section}-stock.webp", quality=90)
    return list(products)


def grocery():
    """Arrange the eight queues and display fixtures in metres, then export in Walk units."""
    env = Grocery3D()
    env.reset(seed=0)
    state = env.state()
    lanes = len(state["lanes"])
    eye = 2.0
    unit = 119.0  # the page's units in one metre
    left, right = -3 * shop.PITCH, (lanes + 2) * shop.PITCH
    near, far = (
        -6.0,
        shop.BACK,
    )  # the environment paints nothing behind where you stand; the page puts a wall there
    pictures = OUT / "grocery3d"
    pictures.mkdir(parents=True, exist_ok=True)
    found = []

    def world(x, y, up):
        """The shop has x along the checkouts, y from you to the way out, and up; here y is down from the eye and z ahead."""
        return [
            round((x - (left + right) / 2) * unit, 1),
            round((eye - up) * unit, 1),
            round((y - (near + far) / 2) * unit, 1),
        ]

    def block(x0, x1, y0, y1, z0, z1, fill, **more):
        a, b = np.array(world(x0, y0, z0)), np.array(world(x1, y1, z1))
        found.append(
            {
                "kind": "box",
                "low": np.minimum(a, b).tolist(),
                "high": np.maximum(a, b).tolist(),
                "color": paint(fill),
                "skin": "paint",
            }
            | more
        )

    def rail(a, b, color, radius=0.01):
        found.append(
            {
                "kind": "rod",
                "a": world(*a),
                "b": world(*b),
                "radius": round(radius * unit, 1),
                "color": paint(color),
                "skin": "paint",
            }
        )

    class Record:
        """Keep the original coordinates instead of projecting the shop onto a screen."""

        def __init__(self):
            self.pen = self

        def at(self, x, y, up):
            return x, y, up

        def line(self, ends, fill, width):
            a, b = ends
            if a[2] == b[2] == 0:  # tile joints extend to the added wall behind the visitor
                if a[1] == shop.NEAR:
                    a = (a[0], near, 0)
                rail(a, b, fill, 0.005)
            else:
                rail(a, b, fill, 0.009)

        def face(self, corners, color, light=1.0):
            x0, y0, z0 = np.min(corners, axis=0)
            x1, y1, z1 = np.max(corners, axis=0)
            if y0 == y1:  # shop front, windows and exit
                block(x0, x1, y0, y0 + 0.02, z0, z1, color, skin="pane" if color == "#a9cfe6" else "paint")
            elif z0 == 0:
                block(x0, x1, near, y1, -0.2, 0, color, skin="stone")
            elif z0 == shop.CEILING:
                block(x0, x1, near, y1, z0, z0 + 0.2, color)
            elif light > 1.2:  # strip lights
                block(x0, x1, y0, y1, z0, z0 + 0.02, color, skin="lamp")
            else:  # conveyor belts
                block(x0, x1, y0, y1, z0 - 0.012, z0, color)

        def box(self, *args):
            block(*args)

        def text(self, *args):
            pass  # the exit sign is painted separately below

    def decal(name, start, end, low, high):
        """Upright picture from left to right as seen by the visitor."""
        origin = np.array(world(*start, high))
        across = world(*end, high) - origin
        down = world(*start, low) - origin
        found.append(
            {
                "kind": "sheet",
                "origin": origin.tolist(),
                "across": across.round(1).tolist(),
                "down": down.round(1).tolist(),
                "picture": f"/rl/scenes/grocery3d/{name}.webp",
                "flip": False,
                "clear": True,
                "soft": False,
            }
        )

    class Flat(shop.View):
        """The environment's own view, looking square on at one upright board, to paint it as a picture."""

        def __init__(self, x0, x1, z0, z1, scale=220):
            self.x, self.corner, self.scale = 0.0, (x0, z1), scale
            self.image = Image.new("RGBA", (int((x1 - x0) * scale), int((z1 - z0) * scale)), (0, 0, 0, 0))
            self.pen = ImageDraw.Draw(self.image)

        def at(self, x, y, up):
            return ((x - self.corner[0]) * self.scale, (self.corner[1] - up) * self.scale)

        def text(self, x, y, up, words, metres, color, bold=True):
            self.pen.text(
                self.at(x, y, up),
                words,
                anchor="mm",
                font=shop.sans(int(metres * self.scale * 1.35), bold),
                fill=color,
            )

    def board(name, x0, x1, y, z0, z1, painter):
        """A board with words on it, painted by the environment and hung where the environment hangs it."""
        flat = Flat(x0, x1, z0, z1)
        focal, shop.FOCAL = shop.FOCAL, flat.scale * y  # the environment sizes round lamps by distance
        try:
            painter(flat)
        finally:
            shop.FOCAL = focal
        flat.image.save(pictures / f"{name}.webp", quality=90)
        decal(name, (x0, y), (x1, y), z0, z1)

    def sign(number, x, kind):
        y, high = shop.HEAD + 1.2, 3.72
        board(
            f"sign{number}",
            x - 1.12,
            x + 1.12,
            y,
            2.72,
            high + 0.36,
            lambda flat: shop.sign(flat, number, x, kind),
        )
        block(x - 1.12, x + 1.12, y + 0.01, y + 0.03, 2.72, high, "#2b2d31")  # the board's back
        for side in (-0.8, 0.8):  # hangers
            rail((x + side, y + 0.015, high), (x + side, y + 0.015, shop.CEILING), "#8d8d8d")

    def outfit(who, pose):
        return who | {
            "build": 0.18 + 0.075 * who["weight"],
            "top": TOPS[who["outfit"] % len(TOPS)],
            "legs": "#263855",
            "skin": SKIN[who["outfit"] % len(SKIN)],
            "hair": HAIR[who["hair"] % len(HAIR)],
            "shoes": "#24242a",
            "hood": who["outfit"] % 5 == 0,
            "style": ("short", "tail", "bun", "long")[who["hair"] % 4],
            "pose": pose,
        }

    def figure(x, y, who):
        pushing = who["load"] != "basket"
        person(found, world, unit, (x, y), outfit(who, "push" if pushing else "carry"))
        if pushing:
            shop.trolley(view, x, y, who)
            # The picture shows the wire sides and goods. Add wheels and end rails for side views.
            for end in (y + 0.42, y + 1.22):
                for side in (-0.26, 0.26):
                    found.append(
                        {
                            "kind": "egg",
                            "middle": world(x + side, end, 0.1),
                            "radii": [4, 11.9, 11.9],
                            "color": "#343940",
                            "skin": "paint",
                            "added": True,
                        }
                    )
            for offset in (0.55, 0.68, 0.81, 0.94, 1.07):
                rail((x - 0.3, y + offset, 0.5), (x + 0.3, y + offset, 0.5), "#7c8087", 0.006)
                for side in (-0.3, 0.3):
                    rail((x + side, y + offset, 0.5), (x + side, y + offset, 1.0), "#7c8087", 0.006)
            for height in (0.5, 0.75, 1.0):
                rail((x - 0.3, y + 1.22, height), (x + 0.3, y + 1.22, height), "#7c8087")
            return
        rng, low = np.random.default_rng(who["goods"]), 0.36 * who["height"]
        block(x + 0.3, x + 0.64, y - 0.11, y + 0.11, low, low + 0.2, "#c8372d")
        for i in range(3):
            block(
                x + 0.32 + i * 0.1,
                x + 0.41 + i * 0.1,
                y - 0.08,
                y + 0.08,
                low + 0.2,
                low + 0.2 + rng.uniform(0.04, 0.1),
                shop.GOODS[rng.integers(len(shop.GOODS))],
            )
        for end in (0.32, 0.62):  # the handle
            rail((x + end, y, low + 0.2), (x + 0.47, y, low + 0.42), "#7a1f19", 0.012)

    def shelves(x, y, section, width=2.4):
        start, end = x - width / 2, x + width / 2
        block(start, end, y, y + 0.42, 0, 2.24, "#394948")
        decal(section, (start, y - 0.02), (end, y - 0.02), 1.88, 2.22)
        for row in range(4):
            bottom = 0.16 + row * 0.42
            block(start, end, y - 0.28, y, bottom - 0.05, bottom, "#ede4cc")
            decal(section + "-stock", (start, y - 0.21), (end, y - 0.21), bottom, bottom + 0.34)

    def register(x, lane):
        kind = lane["kind"]
        shop.till(view, x, kind)
        if kind == "self":
            for dx in (-0.95, 0.95):
                for dy in (0.4, 2):
                    front = shop.HEAD + dy - 0.02
                    block(x + dx - 0.18, x + dx + 0.18, front, front + 0.02, 1.08, 1.41, "#60c8b1", skin="pane")
            return
        # A stocked impulse rack at the end of each conveyor.
        front = shop.HEAD - 0.42
        for bottom in (0.16, 0.45):
            block(x + 0.6, x + 1.25, front - 0.15, front + 0.02, bottom - 0.03, bottom, "#214238")
            decal("Snacks-stock", (x + 0.61, front - 0.1), (x + 1.24, front - 0.1), bottom, bottom + 0.21)
        if kind == "closed":
            return
        for offset in (0.25, 1.66):
            block(x + 0.65, x + 1.2, shop.HEAD + offset, shop.HEAD + offset + 0.05, 0.91, 0.94, "#e89c38")
        block(x + 0.72, x + 1.1, shop.HEAD + 2.16, shop.HEAD + 2.24, 1.25, 1.52, "#1d292e")
        block(x + 0.75, x + 1.07, shop.HEAD + 2.15, shop.HEAD + 2.16, 1.29, 1.48, "#61bea8", skin="pane")
        staff = outfit(lane["cashier"], "stand") | {"top": "#15795d"}
        person(found, world, unit, (x + 0.91, shop.HEAD + 3.3), staff, way=-1)

    view = Record()
    shop.shop(view, lanes)
    sections = grocery_stock(pictures)
    for index, section in enumerate(sections):
        for x in (-2.75, (lanes - 1) * shop.PITCH + 2.75):
            shelves(x, 3.5 + index * 4, section)
    for index in (0, 1, 2, 3, 6, 7, 8, 9):
        shelves(left + 2.1 + index * 3.25, far - 1, sections[index % len(sections)])
    for index, lane in enumerate(state["lanes"]):
        x = index * shop.PITCH
        sign(index + 1, x, lane["kind"])
        register(x, lane)
        for place, shopper in enumerate(lane["queue"]):
            figure(x, shop.HEAD - place * shop.GAP, shopper)
    mid = (lanes - 1) * shop.PITCH / 2
    board("exit", mid - 0.9, mid + 0.9, shop.BACK - 0.045, 2.75, 3.2, lambda flat: shop.shop(flat, lanes))
    # added for the page: the walls the environment never looks at
    for x0, x1, y0, y1 in (
        (left - 0.3, left, near, far),
        (right, right + 0.3, near, far),
        (left, right, near - 0.3, near),
    ):
        block(x0, x1, y0, y1, 0, shop.CEILING, "#e7e2d6", added=True)
    # Leave a clear walkway across the front, stopping short of the longest queue.
    last = shop.HEAD - (max(len(lane["queue"]) for lane in state["lanes"]) - 1) * shop.GAP
    told = {
        "floor": round(eye * unit, 1),
        "wall": round((far - near) / 2 * unit, 1),
        "half": round((far - near) / 2 * unit, 1),
        "across": round((right - left) / 2 * unit, 1),
        "pace": round(((far - near) / 2 - 0.6) / 1.1 * unit, 1),
        "ceiling": round((eye - shop.CEILING) * unit, 1),
        "start": [0, round(((near + far) / 2 + 2.8) * unit, 1)],
        "aisle": {"halfWidth": round((mid + 0.8) * unit, 1), "front": world(0, last - 1.4, 0)[2]},
        "look": [0, -0.045],
        "fov": 50,
        "details": False,
        "solids": found,
    }
    (OUT / "grocery3d.json").write_text(json.dumps(told, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    grocery()
