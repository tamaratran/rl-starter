"""Draw a hotel room wall by wall, with everything lying around in it."""

from PIL import Image, ImageDraw

from worlds.fonts import sans

WIDTH, ROOM, HEIGHT = 960, 540, 640
VIEWS = ("desk", "bed", "bathroom", "wardrobe")
COLORS = {
    "red": "#c8362e",
    "blue": "#2c63c4",
    "green": "#2f8f4e",
    "yellow": "#e6bd22",
    "black": "#2a2c31",
    "white": "#f1f0ea",
    "orange": "#e07a22",
    "purple": "#7a45b5",
}
LINE = "#33302c"
# kind: (width, height, where it can lie, whether it can be striped)
KINDS = {
    "toothbrush": (30, 62, "s", False),
    "bottle": (30, 70, "s", False),
    "mug": (44, 40, "s", False),
    "phone": (34, 60, "s", False),
    "sunglasses": (62, 24, "s", False),
    "passport": (40, 52, "s", False),
    "charger": (58, 40, "s", False),
    "notepad": (54, 30, "s", False),
    "remote": (24, 62, "s", False),
    "book": (64, 36, "s", False),
    "wallet": (48, 30, "s", False),
    "towel": (110, 50, "m", True),
    "laptop": (120, 74, "m", False),
    "backpack": (96, 116, "m", False),
    "shoes": (110, 48, "m", False),
    "hat": (104, 50, "m", True),
    "kettle": (78, 86, "m", False),
    "hair dryer": (96, 76, "m", False),
    "headphones": (80, 80, "m", False),
    "umbrella": (130, 34, "m", True),
    "slippers": (96, 36, "m", False),
    "jacket": (120, 170, "h", True),
    "shirt": (110, 140, "h", True),
    "bathrobe": (120, 200, "h", False),
    "tote bag": (90, 130, "h", True),
}
# Where things can lie on each wall: (x, y, kind of place). Small and medium things stand
# on y; hanging things hang from it.
SLOTS = {
    "desk": [
        *((x, 196, "s") for x in (230, 300, 370, 610, 680)),
        (490, 196, "m"),
        *((x, 338, "s") for x in (215, 395, 575, 700)),
        (300, 338, "m"),
        (485, 338, "m"),
        (640, 338, "m"),
        (820, 150, "h"),
        (100, 505, "m"),
        (830, 510, "m"),
        (560, 520, "m"),
    ],
    "bed": [
        *((x, 352, "s") for x in (60, 110, 160, 800, 850, 900)),
        (330, 392, "m"),
        (480, 400, "m"),
        (640, 392, "m"),
        (170, 520, "m"),
        (460, 525, "m"),
        (780, 520, "m"),
    ],
    "bathroom": [
        *((x, 342, "s") for x in (130, 200, 270, 480, 620, 690, 760, 830)),
        (640, 186, "m"),
        (790, 186, "m"),
        (60, 120, "h"),
        (900, 250, "h"),
        (250, 515, "m"),
        (700, 515, "m"),
    ],
    "wardrobe": [
        *((x, 134, "h") for x in (270, 400, 530, 660)),
        (300, 96, "m"),
        (600, 96, "m"),
        *((x, 452, "m") for x in (290, 460, 630)),
        (820, 330, "s"),
        (880, 330, "s"),
        (90, 515, "m"),
        (850, 515, "m"),
    ],
}


def shade(color, by):
    rgb = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{max(0, min(255, round(c * by))):02x}" for c in rgb)


def cloth(image, points, color, striped, gap=14):
    """Fill a shape, with pale stripes across it when the fabric is striped."""
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    layer = Image.new("RGB", image.size, color)
    if striped:
        pale = "#f6f1e4" if color != COLORS["white"] else "#8d8f96"
        d = ImageDraw.Draw(layer)
        top = int(min(y for _, y in points))
        for y in range(top + gap // 2, int(max(y for _, y in points)), gap):
            d.rectangle((0, y, image.width, y + gap // 3), fill=pale)
    image.paste(layer, (0, 0), mask)
    ImageDraw.Draw(image).line([*points, points[0]], fill=LINE, width=2)


def thing(image, kind, color, striped, x, y, k=1.0):
    """Draw one thing standing on (x, y), or hanging from it."""
    d = ImageDraw.Draw(image)
    w, h, place, _ = KINDS[kind]
    w, h = w * k, h * k
    left = x - w / 2
    top = y if place == "h" else y - h
    dark = shade(color, 0.7)

    def box(a, b, c, e, fill=color, radius=0):
        d.rounded_rectangle(
            (left + a * w, top + b * h, left + c * w, top + e * h),
            radius * k,
            fill=fill,
            outline=LINE,
            width=2,
        )

    def at(px, py):
        return (left + px * w, top + py * h)

    if kind == "toothbrush":
        box(0.05, 0.45, 0.95, 1, fill="#dfe7ea", radius=3)
        d.line([at(0.35, 0.7), at(0.65, 0.08)], fill=color, width=max(3, round(5 * k)))
        d.rectangle((*at(0.5, 0), *at(0.86, 0.16)), fill="#ffffff", outline=LINE)
    elif kind == "bottle":
        box(0.3, 0, 0.7, 0.2, fill="#d9d9d9")
        box(0, 0.18, 1, 1, radius=6)
        box(0.12, 0.45, 0.88, 0.75, fill="#ffffff")
    elif kind == "mug":
        d.arc(
            (*at(0.6, 0.2), *at(1, 0.8)), 270, 90, fill=LINE, width=max(2, round(4 * k))
        )
        box(0, 0, 0.78, 1, radius=4)
    elif kind == "phone":
        box(0, 0, 1, 1, radius=6)
        box(0.1, 0.08, 0.9, 0.86, fill="#1c2733", radius=3)
    elif kind == "sunglasses":
        for a in (0, 0.56):
            d.ellipse((*at(a, 0), *at(a + 0.44, 1)), fill=color, outline=LINE, width=2)
        d.line([at(0.44, 0.4), at(0.56, 0.4)], fill=LINE, width=3)
    elif kind == "passport":
        box(0, 0, 1, 1, radius=3)
        d.ellipse((*at(0.3, 0.25), *at(0.7, 0.58)), outline="#e9d9a0", width=2)
        d.line([at(0.25, 0.76), at(0.75, 0.76)], fill="#e9d9a0", width=2)
    elif kind == "charger":
        d.arc(
            (*at(0.2, 0.1), *at(1, 1.2)),
            180,
            340,
            fill=color,
            width=max(3, round(4 * k)),
        )
        box(0, 0.45, 0.42, 1, radius=4)
        d.line([at(0.12, 0.45), at(0.12, 0.25)], fill=LINE, width=3)
        d.line([at(0.3, 0.45), at(0.3, 0.25)], fill=LINE, width=3)
    elif kind == "notepad":
        box(0, 0.2, 0.8, 1, fill="#fbfaf2")
        box(0, 0.2, 0.8, 0.42)
        d.line([at(0.55, 0.9), at(1, 0.1)], fill=color, width=max(3, round(4 * k)))
    elif kind == "remote":
        box(0, 0, 1, 1, radius=5)
        for row in range(4):
            for col in (0.3, 0.7):
                cx, cy = at(col, 0.22 + row * 0.19)
                d.ellipse(
                    (cx - 2 * k, cy - 2 * k, cx + 2 * k, cy + 2 * k), fill="#e8e8e8"
                )
        cx, cy = at(0.5, 0.09)
        d.ellipse((cx - 3 * k, cy - 3 * k, cx + 3 * k, cy + 3 * k), fill="#d0342c")
    elif kind == "book":
        box(0, 0.3, 1, 1, fill="#f4efe2")
        box(0, 0, 1, 0.72, radius=2)
        box(0.12, 0.16, 0.6, 0.4, fill=shade(color, 1.35))
    elif kind == "wallet":
        box(0, 0, 1, 1, radius=5)
        d.line([at(0, 0.38), at(1, 0.38)], fill=LINE, width=2)
        box(0.72, 0.28, 0.9, 0.52, fill="#d9b24a", radius=2)
    elif kind == "towel":
        for n in range(3):
            a = n / 3
            pts = [at(0, a), at(1, a), at(1, a + 0.33), at(0, a + 0.33)]
            cloth(image, pts, color, striped, gap=max(6, round(9 * k)))
    elif kind == "laptop":
        box(0.08, 0, 0.92, 0.84, radius=4)
        box(0.13, 0.06, 0.87, 0.76, fill="#22303f")
        d.polygon(
            [at(0, 1), at(0.08, 0.84), at(0.92, 0.84), at(1, 1)],
            fill=dark,
            outline=LINE,
        )
    elif kind == "backpack":
        d.arc(
            (*at(0.3, -0.08), *at(0.7, 0.3)),
            180,
            360,
            fill=LINE,
            width=max(3, round(5 * k)),
        )
        box(0, 0.1, 1, 1, radius=22)
        box(0.14, 0.5, 0.86, 0.9, fill=dark, radius=8)
        d.line([at(0.14, 0.34), at(0.86, 0.34)], fill=LINE, width=2)
    elif kind == "shoes":
        for a in (0, 0.5):
            pts = [
                at(a + 0.02, 1),
                at(a + 0.02, 0.2),
                at(a + 0.2, 0.2),
                at(a + 0.26, 0.55),
                at(a + 0.46, 0.7),
                at(a + 0.46, 1),
            ]
            d.polygon(pts, fill=color, outline=LINE)
            d.rectangle(
                (*at(a + 0.02, 0.86), *at(a + 0.46, 1)), fill="#f3f3f3", outline=LINE
            )
    elif kind == "hat":
        pts = [at(0.22, 0.75), at(0.28, 0.1), at(0.72, 0.1), at(0.78, 0.75)]
        d.ellipse((*at(0, 0.55), *at(1, 1)), fill=dark, outline=LINE, width=2)
        cloth(image, pts, color, striped, gap=max(6, round(10 * k)))
    elif kind == "kettle":
        d.arc(
            (*at(0.55, 0.2), *at(1.05, 0.8)),
            270,
            90,
            fill=LINE,
            width=max(3, round(6 * k)),
        )
        d.polygon(
            [at(0.1, 0.3), at(-0.05, 0.2), at(0.1, 0.45)], fill=color, outline=LINE
        )
        box(0.08, 0.12, 0.8, 0.9, radius=10)
        box(0.02, 0.88, 0.86, 1, fill="#3a3d44", radius=3)
        box(0.3, 0, 0.58, 0.14, fill="#3a3d44", radius=3)
    elif kind == "hair dryer":
        box(0, 0.05, 0.78, 0.5, radius=14)
        box(0.72, 0.12, 1, 0.43, fill="#3a3d44")
        d.polygon(
            [at(0.2, 0.48), at(0.46, 0.48), at(0.38, 1), at(0.18, 1)],
            fill=dark,
            outline=LINE,
        )
    elif kind == "headphones":
        d.arc(
            (*at(0.1, 0), *at(0.9, 1.1)),
            180,
            360,
            fill=color,
            width=max(4, round(8 * k)),
        )
        box(0, 0.45, 0.28, 1, radius=8)
        box(0.72, 0.45, 1, 1, radius=8)
    elif kind == "umbrella":
        pts = [at(0.14, 0.15), at(0.9, 0.3), at(0.9, 0.7), at(0.14, 0.85)]
        cloth(image, pts, color, striped, gap=max(5, round(8 * k)))
        d.line([at(0.9, 0.5), at(1, 0.5)], fill=LINE, width=3)
        d.arc(
            (*at(-0.02, 0.2), *at(0.16, 1.1)),
            90,
            270,
            fill="#6b4a2b",
            width=max(3, round(5 * k)),
        )
    elif kind == "slippers":
        for a in (0, 0.52):
            d.rounded_rectangle(
                (*at(a, 0.35), *at(a + 0.46, 1)), 8 * k, fill="#f7f4ec", outline=LINE
            )
            d.rounded_rectangle(
                (*at(a + 0.2, 0.1), *at(a + 0.46, 0.8)), 8 * k, fill=color, outline=LINE
            )
    elif place == "h":
        d.line([at(0.5, 0), at(0.5, 0.06)], fill=LINE, width=3)
        if kind == "tote bag":
            d.arc(
                (*at(0.25, 0.02), *at(0.75, 0.7)),
                180,
                360,
                fill=dark,
                width=max(3, round(5 * k)),
            )
            pts = [at(0.02, 0.36), at(0.98, 0.36), at(0.9, 1), at(0.1, 1)]
            cloth(image, pts, color, striped)
            return
        d.line([at(0.14, 0.14), at(0.5, 0.06), at(0.86, 0.14)], fill="#8a6a44", width=4)
        long = {"shirt": 0.42, "jacket": 0.5, "bathrobe": 0.55}[kind]
        pts = [
            at(0.36, 0.08),
            at(0.64, 0.08),
            at(0.9, 0.16),
            at(1, long),
            at(0.84, long + 0.04),
            at(0.8, 0.3),
            at(0.8, 1),
            at(0.2, 1),
            at(0.2, 0.3),
            at(0.16, long + 0.04),
            at(0, long),
            at(0.1, 0.16),
        ]
        cloth(image, pts, color, striped)
        d.polygon(
            [at(0.36, 0.08), at(0.5, 0.26), at(0.64, 0.08)], fill=dark, outline=LINE
        )
        if kind != "shirt":
            d.line([at(0.5, 0.26), at(0.5, 1)], fill=LINE, width=2)
        if kind == "bathrobe":
            box(0.2, 0.52, 0.8, 0.57, fill=dark)
        if kind == "jacket":
            box(0.26, 0.66, 0.42, 0.8, fill=dark)
            box(0.58, 0.66, 0.74, 0.8, fill=dark)


def bounds(item):
    """The rectangle a thing covers in its picture."""
    w, h, place, _ = KINDS[item["kind"]]
    x, y = item["x"], item["y"]
    top = y if place == "h" else y - h
    return (x - w / 2, top, x + w / 2, top + h)


def floor(d, wall, boards, skirting="#efe9dc"):
    d.rectangle((0, 0, WIDTH, 440), fill=wall)
    d.rectangle((0, 440, WIDTH, ROOM), fill=boards)
    for x in range(-600, WIDTH + 600, 120):
        d.line(
            [(WIDTH / 2 + (x - WIDTH / 2) * 0.55, 440), (x, ROOM)],
            fill=shade(boards, 0.86),
            width=2,
        )
    d.rectangle((0, 428, WIDTH, 442), fill=skirting, outline=shade(skirting, 0.8))


def wood(d, box, color="#9a6b43", radius=4):
    d.rounded_rectangle(box, radius, fill=color, outline=shade(color, 0.6), width=2)


def desk(d):
    floor(d, "#d9cdb8", "#b98f63")
    d.rectangle(
        (40, 60, 150, 300), fill="#bfe0f2", outline="#f4f1ea", width=8
    )  # window
    d.line([(95, 60), (95, 300)], fill="#f4f1ea", width=5)
    d.polygon([(20, 50), (60, 50), (48, 330), (20, 330)], fill="#8b5d6b")
    d.polygon([(130, 50), (172, 50), (172, 330), (144, 330)], fill="#8b5d6b")
    wood(d, (190, 196, 730, 212))  # shelf
    wood(d, (170, 338, 750, 360))  # desk top
    for x in (182, 716):
        wood(d, (x, 360, x + 22, 470), "#7d5535")
    wood(d, (560, 360, 716, 420), "#8a5f3b")
    d.ellipse((630, 384, 646, 396), fill="#d9b24a")
    d.rounded_rectangle(
        (250, 232, 420, 320), 4, fill="#20242b", outline="#0f1114", width=4
    )  # tv
    d.rectangle((325, 320, 345, 338), fill="#0f1114")
    d.polygon(
        [(440, 250), (480, 250), (492, 290), (428, 290)], fill="#f3dfa3", outline=LINE
    )  # lamp
    d.line([(460, 290), (460, 336)], fill=LINE, width=4)
    for x in (790, 850):
        d.ellipse((x - 7, 138, x + 7, 152), fill="#b9a36a", outline=LINE)
    d.rounded_rectangle(
        (400, 400, 520, 418), 6, fill="#5c6f88", outline=LINE, width=2
    )  # chair
    d.rounded_rectangle((410, 300, 510, 404), 10, fill="#6c82a0", outline=LINE, width=2)
    for x in (410, 504):
        d.line([(x, 418), (x, 490)], fill=LINE, width=5)


def bed(d):
    floor(d, "#cfd6cf", "#b98f63")
    d.rounded_rectangle(
        (390, 60, 570, 170), 4, fill="#e9e3d2", outline="#8a6a44", width=6
    )  # picture
    d.polygon(
        [(410, 150), (460, 95), (500, 130), (530, 105), (552, 150)], fill="#7fa58a"
    )
    wood(d, (230, 190, 730, 330), "#7d5535", 14)  # headboard
    d.rounded_rectangle(
        (220, 320, 740, 420), 12, fill="#f6f4ee", outline="#b9b6ab", width=2
    )
    for x in (260, 500):
        d.rounded_rectangle(
            (x, 286, x + 200, 344), 22, fill="#ffffff", outline="#b9b6ab", width=2
        )
    d.rounded_rectangle(
        (210, 392, 750, 470), 10, fill="#7c8fa8", outline="#56667c", width=2
    )
    d.rectangle((228, 470, 732, 486), fill="#5a4630")
    for x in (30, 770):
        wood(d, (x, 352, x + 160, 450), "#8a5f3b")
        d.line([(x, 400), (x + 160, 400)], fill="#5a3d24", width=2)
        for y in (376, 425):
            d.ellipse((x + 74, y - 5, x + 86, y + 5), fill="#d9b24a")
    for x in (110, 850):  # wall lights
        d.polygon(
            [(x - 22, 230), (x + 22, 230), (x + 14, 262), (x - 14, 262)],
            fill="#f3dfa3",
            outline=LINE,
        )


def bathroom(d):
    d.rectangle((0, 0, WIDTH, 440), fill="#dfeaea")
    for x in range(0, WIDTH, 60):
        d.line([(x, 0), (x, 440)], fill="#c9d8d8")
    for y in range(20, 440, 60):
        d.line([(0, y), (WIDTH, y)], fill="#c9d8d8")
    d.rectangle((0, 440, WIDTH, ROOM), fill="#8f9aa0")
    for x in range(-600, WIDTH + 600, 150):
        d.line(
            [(WIDTH / 2 + (x - WIDTH / 2) * 0.55, 440), (x, ROOM)],
            fill="#7b868c",
            width=2,
        )
    d.rounded_rectangle(
        (300, 70, 540, 300), 6, fill="#c4dde6", outline="#f5f5f5", width=8
    )  # mirror
    d.line([(330, 250), (420, 110)], fill="#e3f0f4", width=10)
    d.rounded_rectangle(
        (90, 342, 870, 368), 4, fill="#f4f2ee", outline="#b8b4ab", width=2
    )
    wood(d, (110, 368, 850, 470), "#6f7f86")
    d.line([(480, 368), (480, 470)], fill="#4f5c62", width=2)
    d.ellipse((340, 332, 440, 352), fill="#d5dcdf", outline="#9aa3a7", width=2)  # basin
    d.line([(390, 332), (390, 306), (410, 306)], fill="#a8b0b4", width=7)
    d.rounded_rectangle(
        (570, 186, 860, 200), 3, fill="#f4f2ee", outline="#b8b4ab", width=2
    )
    for x in (60, 900):
        y = 110 if x == 60 else 240
        d.ellipse((x - 7, y - 4, x + 7, y + 10), fill="#b8bec2", outline=LINE)


def wardrobe(d):
    floor(d, "#d9cdb8", "#b98f63")
    wood(d, (190, 30, 740, 470), "#8a5f3b")
    d.rectangle((208, 46, 722, 456), fill="#4a3524")
    wood(d, (208, 96, 722, 108), "#a87a4e", 0)  # top shelf
    d.line([(208, 130), (722, 130)], fill="#c9ccd1", width=6)  # rail
    wood(d, (208, 452, 722, 462), "#a87a4e", 0)
    wood(d, (120, 30, 196, 470), "#9a6b43")  # open doors
    wood(d, (734, 30, 760, 470), "#9a6b43")
    wood(d, (790, 330, 920, 440), "#6f6f73")  # safe on a stand
    d.ellipse((842, 370, 868, 396), fill="#2c2d30", outline="#b9b9bd", width=3)
    d.rounded_rectangle(
        (800, 150, 910, 290), 6, fill="#f1ead6", outline="#8a6a44", width=4
    )
    for y in range(175, 280, 18):
        d.line([(814, y), (896, y)], fill="#9c9684", width=2)


ROOMS = {"desk": desk, "bed": bed, "bathroom": bathroom, "wardrobe": wardrobe}


def draw(state):
    """The wall the guest is facing, with the open suitcase along the bottom."""
    image = Image.new("RGB", (WIDTH, HEIGHT), "#22201d")
    d = ImageDraw.Draw(image)
    ROOMS[state["view"]](d)
    here = [i for i in state["items"] if i["view"] == state["view"] and not i["packed"]]
    for item in sorted(here, key=lambda i: (KINDS[i["kind"]][2] != "h", i["y"])):
        thing(
            image,
            item["kind"],
            COLORS[item["color"]],
            item["striped"],
            item["x"],
            item["y"],
        )
    d.rectangle((0, ROOM, WIDTH, HEIGHT), fill="#2b2622")
    d.rounded_rectangle(
        (8, ROOM + 8, WIDTH - 8, HEIGHT - 8),
        10,
        fill="#b7a78d",
        outline="#6d5f50",
        width=2,
    )
    d.text(
        (22, ROOM + 20), "Suitcase", font=sans(13, True), fill="#3b332c", anchor="lm"
    )
    number = VIEWS.index(state["view"]) + 1
    d.text(
        (WIDTH - 22, ROOM + 20),
        f"Wall {number} of 4",
        font=sans(13),
        fill="#3b332c",
        anchor="rm",
    )
    for item in state["items"]:
        if item["packed"]:
            w, h, _, _ = KINDS[item["kind"]]
            k = min(52 / w, 52 / h, 1)
            x = cell(item["packed"])
            y = ROOM + 34 if KINDS[item["kind"]][2] == "h" else ROOM + 90
            thing(image, item["kind"], COLORS[item["color"]], item["striped"], x, y, k)
    return image


def cell(place):
    """Where the n-th thing in the suitcase sits along the strip."""
    return 60 + (place - 1) * 60
