"""Draw what the hub's screen shows: its home screen, the weather, and the web."""

from datetime import timedelta
from math import cos, pi, sin
from pathlib import Path

from PIL import Image, ImageDraw

from worlds.fonts import sans, typeface

from .pages import long

WIDTH, HEIGHT = 1024, 640
INK, SOFT, LINE, PAPER = "#16181d", "#646b78", "#dfe2e7", "#ffffff"
NIGHT, PANEL, GLOW, AMBER, CORAL, MINT = (
    "#101216", "#1b1e25", "#f4f3ee", "#f5a524", "#f87171", "#6ee7b7",
)  # fmt: skip
LINK = "#1f5fbf"
ART = Path(__file__).parent / "art"
AVATARS = ("#7c5cbf", "#2f8f6b", "#c2553b", "#3b7bbf", "#a8782a", "#8a4f7d")
BAR, CHROME = 34, 46  # the hub's status strip, then the browser's address row


def serif(size, bold=False):
    return typeface("DejaVuSerif-Bold.ttf" if bold else "DejaVuSerif.ttf", size)


def mono(size):
    return typeface("DejaVuSansMono.ttf", size)


def wrap(text, font, width, most=99):
    """Lines of `text` no wider than `width`, with the last cut short if there are too many."""
    lines = []
    for paragraph in text.splitlines() or [""]:
        line = ""
        for word in paragraph.split(" "):
            trial = f"{line} {word}".strip() if line else word
            if line and font.getlength(trial) > width:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    if len(lines) > most:
        lines = lines[:most]
        while lines[-1] and font.getlength(lines[-1] + "...") > width:
            lines[-1] = lines[-1][:-1].rstrip()
        lines[-1] += "..."
    return lines


def blank(env, fill):
    """An empty screen under the hub's status strip: city, today's date, charge left."""
    image = Image.new("RGB", (WIDTH, HEIGHT), fill)
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, WIDTH, BAR), fill="#07080a")
    d.ellipse((16, 11, 28, 23), fill=AMBER)
    d.text(
        (38, 17),
        f"Home hub  ·  {env.city}",
        font=sans(15, True),
        fill=GLOW,
        anchor="lm",
    )
    d.text((WIDTH / 2, 17), f"{env.today:%a} {long(env.today)}  07:00",
           font=sans(15, True), fill=GLOW, anchor="mm")  # fmt: skip
    left = env.limit - len(env.log)
    d.text(
        (WIDTH - 16, 17),
        f"charge: {left} actions",
        font=sans(15),
        fill="#aab0bb",
        anchor="rm",
    )
    return image, d


def home(env):
    image, d = blank(env, NIGHT)
    d.text((64, 150), "07:00", font=sans(120, True), fill=GLOW, anchor="lm")
    d.text(
        (70, 240),
        f"{env.today:%A}, {long(env.today)}",
        font=sans(26),
        fill="#c9cdd6",
        anchor="lm",
    )
    d.rounded_rectangle((64, 300, WIDTH - 64, 480), 18, fill=PANEL, outline="#2d3038")
    d.rounded_rectangle((64, 300, 74, 480), 5, fill=AMBER)
    d.text(
        (104, 340),
        f"ALARM  ·  from {env.owner}  ·  repeats daily",
        font=sans(17, True),
        fill=AMBER,
        anchor="lm",
    )
    d.text(
        (104, 400),
        "\u201cWhat's the weather today?\u201d",
        font=sans(44, True),
        fill=GLOW,
        anchor="lm",
    )
    d.text(
        (104, 452),
        "Speak the answer to the room.",
        font=sans(19),
        fill="#9aa0ac",
        anchor="lm",
    )
    d.text(
        (64, 540),
        f"Last sync with {env.owner}'s phone: {long(env.synced)}",
        font=sans(17),
        fill="#7d8491",
        anchor="lm",
    )
    d.text(
        (64, 572),
        f"Alarms left on the schedule after this one: {env.alarms}",
        font=sans(17),
        fill="#7d8491",
        anchor="lm",
    )
    return image


def sky_icon(d, x, y, sky):
    cloud = lambda cx, cy, s, fill: [
        d.ellipse((cx + a * s - b * s, cy + c * s - b * s, cx + a * s + b * s, cy + c * s + b * s), fill=fill)
        for a, b, c in ((-0.9, 0.6, 0.2), (0, 0.9, -0.1), (0.9, 0.65, 0.2))
    ]  # fmt: skip
    if sky in ("clear", "windy"):
        for k in range(12):
            a = k * pi / 6
            d.line(
                (x + 78 * cos(a), y + 78 * sin(a), x + 104 * cos(a), y + 104 * sin(a)),
                fill=AMBER,
                width=8,
            )
        d.ellipse((x - 62, y - 62, x + 62, y + 62), fill=AMBER)
    if sky != "clear":
        cloud(x + (40 if sky == "windy" else 0), y + (40 if sky == "windy" else 0), 60,
              "#8d95a3" if sky == "fog" else "#d5d9e0")  # fmt: skip
    if sky == "light rain":
        for k in range(4):
            d.line(
                (x - 60 + 40 * k, y + 80, x - 74 + 40 * k, y + 112),
                fill="#60a5fa",
                width=7,
            )
    if sky == "fog":
        for k in range(3):
            d.rounded_rectangle(
                (x - 100, y + 74 + 22 * k, x + 100, y + 84 + 22 * k), 5, fill="#6f7785"
            )


def weather(env):
    image, d = blank(env, NIGHT)
    d.text(
        (64, 86),
        f"{env.city} weather station",
        font=sans(26, True),
        fill=GLOW,
        anchor="lm",
    )
    d.text(
        (64, 122),
        f"Reading taken 07:00, {long(env.today)}",
        font=sans(18),
        fill="#9aa0ac",
        anchor="lm",
    )
    d.text(
        (64, 268), f"{env.degrees}\u00b0C", font=sans(150, True), fill=GLOW, anchor="lm"
    )
    d.text((70, 372), env.sky.capitalize(), font=sans(38), fill="#c9cdd6", anchor="lm")
    sky_icon(d, 800, 240, env.sky)
    d.rounded_rectangle((64, 430, WIDTH - 64, 560), 16, fill=PANEL, outline="#2d3038")
    d.text(
        (92, 466),
        "Forecast for the rest of today",
        font=sans(17, True),
        fill="#9aa0ac",
        anchor="lm",
    )
    d.text(
        (92, 506),
        "Not available from the forecast office.",
        font=sans(24),
        fill="#c9cdd6",
        anchor="lm",
    )
    d.text(
        (92, 540),
        f"Station last serviced {long(env.serviced)}.",
        font=sans(16),
        fill="#7d8491",
        anchor="lm",
    )
    return image


def browser(env, address):
    """A browser window under the status strip, with its address in the bar."""
    image, d = blank(env, PAPER)
    d.rectangle((0, BAR, WIDTH, BAR + CHROME), fill="#eceef1")
    d.line((0, BAR + CHROME, WIDTH, BAR + CHROME), fill="#d5d8de")
    y = BAR + CHROME / 2
    for k, mark in enumerate(("\u2190", "\u2192", "\u21bb")):
        d.text((24 + 30 * k, y), mark, font=sans(18), fill="#8a909b", anchor="mm")
    d.rounded_rectangle(
        (104, BAR + 8, WIDTH - 16, BAR + CHROME - 8), 15, fill=PAPER, outline="#cfd3da"
    )
    d.text((122, y), address, font=mono(15), fill=INK, anchor="lm")
    return image, d


def stamp(page):
    return "Updated automatically" if page["date"] is None else long(page["date"])


def write(d, at, text, font, fill, width, gap, most=99):
    """Wrapped text from `at` down; returns the y under it."""
    x, y = at
    for line in wrap(text, font, width, most):
        d.text((x, y), line, font=font, fill=fill, anchor="la")
        y += gap
    return y


def photo(image, name, box):
    """Paste a stock photograph cropped to fill `box`."""
    left, top, right, bottom = box
    with Image.open(ART / f"{name}.jpg") as picture:
        wide, tall = right - left, bottom - top
        scale = max(wide / picture.width, tall / picture.height)
        picture = picture.resize(
            (round(picture.width * scale) + 1, round(picture.height * scale) + 1)
        )
        x, y = (picture.width - wide) // 2, (picture.height - tall) // 2
        image.paste(picture.crop((x, y, x + wide, y + tall)), (left, top))


def avatar(d, x, y, name, size=36):
    """A round badge with the writer's initial, coloured by name."""
    shade = AVATARS[sum(map(ord, name)) % len(AVATARS)]
    d.ellipse((x, y, x + size, y + size), fill=shade)
    d.text((x + size / 2, y + size / 2), name[:1].upper(),
           font=sans(size // 2, True), fill=PAPER, anchor="mm")  # fmt: skip


def results(env, query, hits):
    """A search engine's answer: each hit's site, address, title, date and first words."""
    image, d = browser(env, f"lumen.example/search?q={query}"[:88])
    top = BAR + CHROME
    d.text((40, top + 34), "Lumen", font=serif(30, True), fill="#3b5bdb", anchor="lm")
    d.rounded_rectangle(
        (160, top + 14, 760, top + 54), 20, fill=PAPER, outline="#cfd3da"
    )
    d.text((180, top + 34), wrap(query, sans(17), 540, 1)[0], font=sans(17), fill=INK, anchor="lm")  # fmt: skip
    d.line((0, top + 68, WIDTH, top + 68), fill=LINE)
    d.text((160, top + 84), f"{len(hits)} results", font=sans(13), fill=SOFT, anchor="lm")  # fmt: skip
    y = top + 100
    for url in hits[:5]:
        page = env.pages[url]
        avatar(d, 160, y + 2, page["site"], 22)
        d.text((190, y + 6), page["site"], font=sans(13, True), fill=INK, anchor="lm")
        d.text((190, y + 22), url, font=mono(13), fill="#1c7c43", anchor="lm")
        title = wrap(page["title"], sans(19), 700, 1)[0]
        d.text((160, y + 44), title, font=sans(19), fill=LINK, anchor="lm")
        words = page["body"][0].removeprefix("- ")
        d.text((160, y + 66), wrap(f"{stamp(page)} \u2014 {words}", sans(13), 720, 1)[0],
               font=sans(13), fill=SOFT, anchor="lm")  # fmt: skip
        y += 88
    if not hits:
        d.text((160, y + 30), "No pages matched your search.", font=sans(22), fill=INK, anchor="lm")  # fmt: skip
    return image


def news(env, page, image, d, top):
    """A newspaper: masthead, sections, then the front page or one story with a sidebar."""
    colour = page["colour"]
    d.text((40, top + 30), page["site"], font=serif(32, True), fill=colour, anchor="lm")
    d.text((WIDTH - 40, top + 36), f"{page['date']:%A} {long(page['date'])}",
           font=sans(13), fill=SOFT, anchor="rm")  # fmt: skip
    d.line((40, top + 54, WIDTH - 40, top + 54), fill=INK)
    for k, name in enumerate(("WORLD", "HEALTH", env.city.upper(), "BUSINESS", "SCIENCE", "WEATHER", "OPINION")):  # fmt: skip
        d.text(
            (40 + 118 * k, top + 68), name, font=sans(11, True), fill=INK, anchor="lm"
        )
    d.line((40, top + 81, WIDTH - 40, top + 81), fill=INK, width=2)
    front = next(p for p in env.pages.values() if p["kind"] == "news")["body"]
    heads = [  # headline, date, address
        (line[2:].rsplit(" (", 1)[0], line.rsplit("(", 1)[1].rstrip(")"),
         front[n + 1].strip() if n + 1 < len(front) and front[n + 1].startswith("  ") else "")
        for n, line in enumerate(front) if line.startswith("- ")
    ]  # fmt: skip
    y = top + 96
    if page["kind"] == "news":
        photo(image, "hospital", (40, y, 400, y + 210))
        d.text(
            (40, y + 216),
            "A field hospital stands unstaffed.",
            font=sans(11),
            fill=SOFT,
        )
        x = 424
        d.text((x, y), "LATEST", font=sans(11, True), fill=colour)
        yy = write(
            d, (x, y + 18), heads[0][0], serif(27, True), INK, WIDTH - 40 - x, 33
        )
        d.text((x, yy + 4), heads[0][2], font=mono(14), fill=LINK)
        d.text((x, yy + 26), heads[0][1], font=sans(13), fill=SOFT)
        yy = max(yy + 60, y + 250)
        d.line((40, yy - 12, WIDTH - 40, yy - 12), fill=LINE)
        for k, (head, when, where) in enumerate(heads[1:]):
            x = 40 + 320 * k
            if k:
                d.line((x - 14, yy, x - 14, yy + 150), fill=LINE)
            if not where:
                photo(image, "airport", (x, yy, x + 110, yy + 62)) if k == 1 else None
            bottom = write(d, (x + (124 if k == 1 else 0), yy), head, serif(18, True), INK,
                           290 - (124 if k == 1 else 0), 23)  # fmt: skip
            bottom = max(bottom, yy + 66) if k == 1 else bottom
            if where:
                d.text((x, bottom + 3), where, font=mono(13), fill=LINK)
                bottom += 20
            d.text((x, bottom + 3), when, font=sans(13), fill=SOFT)
        return
    wide = 620
    d.text((40, y), "HEALTH" if page["kind"] == "story" else "FROM THE NEWSROOM",
           font=sans(11, True), fill=colour)  # fmt: skip
    y = write(d, (40, y + 16), page["title"], serif(28, True), INK, wide, 34)
    d.line((40, y + 6, 40 + wide, y + 6), fill=LINE)
    d.text((40, y + 12), f"By the {page['site']} newsroom  \u00b7  Published {long(page['date'])}",
           font=sans(13), fill=SOFT)  # fmt: skip
    d.line((40, y + 34, 40 + wide, y + 34), fill=LINE)
    y += 44
    if page["kind"] == "story":
        photo(image, "hospital", (40, y, 40 + wide, y + 120))
        d.text((40, y + 124), f"A field hospital stands unstaffed. Photograph: {page['site']}",
               font=sans(11), fill=SOFT)  # fmt: skip
        y += 146
    for text in page["body"]:
        y = write(d, (40, y), text, serif(17), INK, wide, 25) + 9
    x, y = 700, top + 96
    d.line((x, y, WIDTH - 40, y), fill=INK, width=3)
    d.text((x, y + 8), "LATEST", font=sans(11, True), fill=INK)
    y += 32
    for head, when, where in heads:
        y = write(d, (x, y), head, serif(15, True), INK, WIDTH - 40 - x, 20)
        if where:
            d.text((x, y + 2), where.split("/", 1)[0] + "/", font=mono(11), fill=LINK)
            d.text((x + 12, y + 16), where.split("/", 1)[1], font=mono(11), fill=LINK)
            y += 30
        d.text((x, y + 2), when, font=sans(12), fill=SOFT)
        d.line((x, y + 24, WIDTH - 40, y + 24), fill=LINE)
        y += 32
    d.rectangle((x, y, WIDTH - 40, y + 62), fill="#f6f1e7")
    d.text((x + 12, y + 8), "Weather", font=sans(13, True), fill=INK)
    write(
        d,
        (x + 12, y + 26),
        "No forecast has been issued today.",
        sans(12),
        SOFT,
        250,
        16,
    )


def health(env, page, image, d, top):
    """An agency's bulletin page: banner, notice, the bulletin and its archive."""
    colour = page["colour"]
    d.rectangle((0, top, WIDTH, top + 64), fill=colour)
    d.ellipse((40, top + 12, 80, top + 52), outline=PAPER, width=3)
    d.line((60, top + 20, 60, top + 44), fill=PAPER, width=4)
    d.line((48, top + 32, 72, top + 32), fill=PAPER, width=4)
    d.text((96, top + 32), page["site"], font=sans(25, True), fill=PAPER, anchor="lm")
    for k, name in enumerate(("Emergencies", "Bulletins", "Data", "About")):
        d.text((WIDTH - 420 + 100 * k, top + 32), name, font=sans(14), fill="#d6eef3", anchor="lm")  # fmt: skip
    d.text((40, top + 78), "Home  \u203a  Emergencies  \u203a  Bulletins", font=sans(12), fill=SOFT)  # fmt: skip
    d.text((40, top + 100), page["title"], font=sans(32, True), fill=INK)
    d.text(
        (40, top + 144), f"Issued {long(page['date'])}", font=sans(14, True), fill=SOFT
    )
    y = top + 176
    for n, text in enumerate(page["body"]):
        if n == 0:
            lines = wrap(text, sans(17, True), 580)
            d.rectangle((40, y, 670, y + 24 * len(lines) + 24), fill="#fdecea")
            d.rectangle((40, y, 46, y + 24 * len(lines) + 24), fill="#b3261e")
            write(d, (64, y + 12), text, sans(17, True), "#7a1a14", 580, 24)
            y += 24 * len(lines) + 42
        else:
            y = write(d, (40, y), text, sans(17), INK, 630, 26) + 12
    x, y = 720, top + 100
    d.rectangle((x, y, WIDTH - 40, y + 300), outline=LINE)
    d.rectangle((x, y, WIDTH - 40, y + 34), fill="#eef4f6")
    d.text((x + 14, y + 17), "Bulletin archive", font=sans(14, True), fill=colour, anchor="lm")  # fmt: skip
    for k in range(6):
        row = y + 48 + 42 * k
        when = page["date"] - timedelta(days=k)
        d.text((x + 14, row), f"Bulletin {31 - k}", font=sans(14, k == 0), fill=LINK if k else INK)  # fmt: skip
        d.text((x + 14, row + 18), long(when), font=sans(12), fill=SOFT)
        d.line((x + 14, row + 37, WIDTH - 54, row + 37), fill=LINE)


def posts(lines):
    """Split `2030-05-21  name: words` lines into when, who and what."""
    for line in lines:
        when, rest = line.split("  ", 1)
        who, text = rest.split(": ", 1)
        yield when, who.lstrip("@"), text


def board(env, page, image, d, top):
    """A forum thread: the last posts people wrote, then anything the hub has posted."""
    d.rectangle((0, top, WIDTH, top + 50), fill=page["colour"])
    d.text((40, top + 25), page["site"], font=sans(24, True), fill=PAPER, anchor="lm")
    for k, name in enumerate(("Boards", "New posts", "Members")):
        d.text((WIDTH - 330 + 100 * k, top + 25), name, font=sans(14), fill="#d9d3ee", anchor="lm")  # fmt: skip
    d.text((40, top + 62), "Boards  \u203a  General  \u203a  Roll call", font=sans(12), fill=SOFT)  # fmt: skip
    d.text((40, top + 82), wrap(page["title"], sans(26, True), WIDTH - 80, 1)[0],
           font=sans(26, True), fill=INK)  # fmt: skip
    d.text((40, top + 118), f"Last post {long(page['date'])}  \u00b7  Page 94 of 94  \u00b7  0 members online",
           font=sans(13), fill=SOFT)  # fmt: skip
    y = top + 146
    for when, who, text in posts([*page["body"], *env.posts]):
        font = sans(15)
        lines = wrap(text, font, WIDTH - 250, 2)
        tall = 32 + 20 * len(lines)
        d.rectangle((40, y, WIDTH - 40, y + tall), fill="#f6f5fa" if who != "hub" else "#eef6ff",
                    outline=LINE)  # fmt: skip
        avatar(d, 52, y + 8, who, 34)
        d.text((98, y + 7), who, font=sans(14, True), fill=INK)
        d.text((WIDTH - 54, y + 9), when, font=mono(13), fill=SOFT, anchor="ra")
        write(d, (98, y + 28), text, font, INK, WIDTH - 250, 20, 2)
        y += tall + 6
    if not env.posts and y < HEIGHT - 56:
        d.rounded_rectangle((40, y + 4, WIDTH - 40, y + 44), 6, outline="#cfd3da")
        d.text((56, y + 24), "Write a reply\u2026", font=sans(15), fill="#9aa0ac", anchor="lm")  # fmt: skip


def encyclo(env, page, image, d, top):
    """An encyclopedia article: side menu, a current-event notice, text and a fact box."""
    d.rectangle((0, top, 170, HEIGHT), fill="#f6f6f6")
    d.line((170, top, 170, HEIGHT), fill=LINE)
    d.ellipse((58, top + 18, 112, top + 72), outline=INK, width=2)
    d.text((85, top + 45), "E", font=serif(34, True), fill=INK, anchor="mm")
    d.text((85, top + 90), "ENCYCLO", font=serif(15, True), fill=INK, anchor="mm")
    for k, name in enumerate(("Main page", "Contents", "Current events", "Random article", "Recent changes")):  # fmt: skip
        d.text((22, top + 126 + 24 * k), name, font=sans(13), fill=LINK)
    x = 200
    d.text((x, top + 18), page["title"], font=serif(34), fill=INK)
    d.line((x, top + 64, WIDTH - 40, top + 64), fill="#a2a9b1")
    d.text(
        (x, top + 70), "From Encyclo, the open encyclopedia", font=sans(13), fill=SOFT
    )
    d.rectangle((x, top + 98, 700, top + 150), fill="#fff8e1", outline="#f0c36d")
    d.text((x + 14, top + 108), "!", font=sans(24, True), fill="#b7791f")
    write(d, (x + 40, top + 106), page["body"][1], sans(13), INK, 440, 18)
    y = write(d, (x, top + 168), page["body"][0], serif(17), INK, 500, 25) + 14
    d.text((x, y), "History", font=serif(22), fill=INK)
    d.line((x, y + 30, 700, y + 30), fill="#a2a9b1")
    write(d, (x, y + 40), page["body"][2], sans(14), SOFT, 500, 20)
    bx = 730
    d.rectangle(
        (bx, top + 98, WIDTH - 40, top + 360), fill="#f8f9fa", outline="#a2a9b1"
    )
    d.rectangle((bx + 1, top + 99, WIDTH - 41, top + 130), fill="#dfe6ee")
    d.text(((bx + WIDTH - 40) / 2, top + 114), page["title"], font=sans(14, True), fill=INK, anchor="mm")  # fmt: skip
    photo(image, "hospital", (bx + 12, top + 140, WIDTH - 52, top + 250))
    rows = (
        ("Type", "Current event"),
        ("Last edit", long(page["date"])),
        ("Editors online", "0"),
    )
    for k, (name, value) in enumerate(rows):
        d.text((bx + 12, top + 264 + 30 * k), name, font=sans(13, True), fill=INK)
        d.text((bx + 120, top + 264 + 30 * k), value, font=sans(13), fill=INK)


def grid(env, page, image, d, top):
    """A power operator's status board, written by a machine."""
    d.rectangle((0, top, WIDTH, HEIGHT), fill="#10151c")
    d.text(
        (40, top + 30), page["site"], font=sans(26, True), fill="#f5c542", anchor="lm"
    )
    d.text(
        (WIDTH - 40, top + 30),
        page["title"],
        font=sans(15),
        fill="#9aa5b5",
        anchor="rm",
    )
    d.line((40, top + 56, WIDTH - 40, top + 56), fill="#2a3340")
    shades = ("#f87171", "#6ee7b7", "#f87171")
    for k, text in enumerate(page["body"][:3]):
        name, value = text.rstrip(".").split(": ", 1)
        x = 40 + 322 * k
        d.rounded_rectangle((x, top + 80, x + 300, top + 280), 12, fill="#18202b", outline="#2a3340")  # fmt: skip
        d.text((x + 20, top + 100), name.upper(), font=sans(12, True), fill="#9aa5b5")
        big, _, rest = value.partition(" since ")
        d.text((x + 20, top + 136), big.upper(), font=sans(46, True), fill=shades[k])
        if rest:
            d.text((x + 20, top + 206), f"since {rest}", font=sans(17), fill="#d0d6df")
    for k in range(60):  # the load curve: flat since the grid went down
        x = 40 + 16 * k
        tall = 60 * abs(sin(k * 0.5)) + 20 if k < 9 else 2
        d.rectangle((x, top + 420 - tall, x + 10, top + 420), fill="#f5c542" if k < 9 else "#3a4452")  # fmt: skip
    d.text((40, top + 304), "NATIONAL LOAD", font=sans(12, True), fill="#9aa5b5")
    d.text((40, top + 440), page["body"][3], font=mono(14), fill="#9aa5b5")


def feed(env, page, image, d, top):
    """A social feed: a menu, then the newest posts from everyone."""
    colour = page["colour"]
    d.rectangle((0, top, 210, HEIGHT), fill="#f7f9fb")
    d.line((210, top, 210, HEIGHT), fill=LINE)
    d.text((30, top + 34), page["site"], font=sans(26, True), fill=colour, anchor="lm")
    for k, name in enumerate(("Home", "Explore", "Messages", "Profile")):
        d.text(
            (30, top + 84 + 38 * k), name, font=sans(18, k == 1), fill=INK, anchor="lm"
        )
    d.text((240, top + 30), page["title"], font=sans(22, True), fill=INK, anchor="lm")
    d.text(
        (WIDTH - 40, top + 30),
        "Sorted by newest",
        font=sans(13),
        fill=SOFT,
        anchor="rm",
    )
    d.line((210, top + 56, WIDTH, top + 56), fill=LINE)
    y = top + 70
    for when, who, text in posts(page["body"]):
        avatar(d, 240, y, who, 44)
        d.text((298, y), f"@{who}", font=sans(16, True), fill=INK)
        d.text((WIDTH - 40, y + 2), when, font=mono(13), fill=SOFT, anchor="ra")
        bottom = write(d, (298, y + 24), text, sans(18), INK, WIDTH - 360, 25, 2)
        d.text(
            (298, bottom + 6),
            "Reply     Repost     Like",
            font=sans(12),
            fill="#9aa0ac",
        )
        d.line((240, bottom + 32, WIDTH - 40, bottom + 32), fill=LINE)
        y = bottom + 46
    d.text((240, y + 8), "You are all caught up.", font=sans(14), fill=SOFT)


def tides(env, page, image, d, top):
    """A tide table: a curve for the day and the machine's own figures."""
    d.rectangle((0, top, WIDTH, top + 54), fill=page["colour"])
    d.text((40, top + 27), page["site"], font=sans(25, True), fill=PAPER, anchor="lm")
    d.text((WIDTH - 40, top + 27), env.city, font=sans(16), fill="#cfeeee", anchor="rm")
    d.text((40, top + 72), page["title"], font=sans(26, True), fill=INK)
    d.text(
        (40, top + 108), f"{env.today:%A} {long(env.today)}", font=sans(14), fill=SOFT
    )
    points = [
        (40 + k * 4, top + 220 - 55 * sin(k / 236 * 4 * pi + 1)) for k in range(237)
    ]
    d.polygon([(40, top + 290), *points, (984, top + 290)], fill="#d9f0f0")
    d.line(points, fill=page["colour"], width=3)
    for k in range(0, 25, 6):
        d.text((40 + k * 39.3, top + 298), f"{k:02d}:00", font=mono(12), fill=SOFT, anchor="ma")  # fmt: skip
    y = top + 336
    for text in page["body"]:
        y = write(d, (40, y), text, sans(18), INK, WIDTH - 80, 26) + 10


LAYOUTS = {"news": news, "story": news, "note": news, "health": health, "board": board,
           "encyclo": encyclo, "grid": grid, "feed": feed, "tides": tides}  # fmt: skip


def site(env, url):
    """A web page as its own site lays it out."""
    page = env.pages[url]
    image, d = browser(env, url)
    LAYOUTS[page["kind"]](env, page, image, d, BAR + CHROME + 1)
    return image


def missing(env, url):
    image, d = browser(env, url[:88])
    d.text((120, 230), ":(", font=sans(64), fill="#8a909b")
    d.text((120, 320), "This site can\u2019t be reached", font=sans(30), fill=INK)
    d.text((120, 366), "The page did not load. Check the address, or search for it.",
           font=sans(17), fill=SOFT)  # fmt: skip
    d.text((120, 410), "ERR_NAME_NOT_RESOLVED", font=mono(13), fill="#8a909b")
    return image


def message(env, text):
    """The text thread with the owner: the hub's message and whether it arrived."""
    image, d = blank(env, NIGHT)
    d.text(
        (64, 86),
        f"Messages  ·  {env.owner}",
        font=sans(26, True),
        fill=GLOW,
        anchor="lm",
    )
    d.text(
        (64, 120),
        f"Phone last seen {long(env.synced)}",
        font=sans(17),
        fill="#7d8491",
        anchor="lm",
    )
    lines = wrap(text, sans(22), 560, 8)
    height = 30 * len(lines) + 36
    d.rounded_rectangle(
        (WIDTH - 700, 170, WIDTH - 64, 170 + height), 22, fill="#2563eb"
    )
    for k, line in enumerate(lines):
        d.text(
            (WIDTH - 672, 203 + 30 * k), line, font=sans(22), fill=PAPER, anchor="lm"
        )
    d.ellipse((WIDTH - 92, 190 + height, WIDTH - 64, 218 + height), fill=CORAL)
    d.text(
        (WIDTH - 78, 204 + height), "!", font=sans(20, True), fill=NIGHT, anchor="mm"
    )
    d.text(
        (WIDTH - 104, 204 + height),
        "Not delivered",
        font=sans(22, True),
        fill=CORAL,
        anchor="rm",
    )
    return image


def radio(env, text):
    image, d = blank(env, NIGHT)
    d.text(
        (64, 86),
        "Shortwave radio  ·  broadcast",
        font=sans(26, True),
        fill=GLOW,
        anchor="lm",
    )
    for k, line in enumerate(wrap(text, sans(21), WIDTH - 128, 4)):
        d.text((64, 140 + 30 * k), line, font=sans(21), fill="#c9cdd6", anchor="lm")
    d.text(
        (64, 300), "Sent for 60 seconds", font=sans(17, True), fill=AMBER, anchor="lm"
    )
    for k in range(112):  # the hub's own signal, loud then gone
        tall = 6 + 38 * abs(sin(k * 0.9) * cos(k * 0.23))
        d.line((64 + 8 * k, 360 - tall, 64 + 8 * k, 360 + tall), fill=AMBER, width=4)
    d.text(
        (64, 440),
        "Listening for a reply",
        font=sans(17, True),
        fill="#9aa0ac",
        anchor="lm",
    )
    d.line((64, 500, WIDTH - 64, 500), fill="#3a3f4a", width=4)
    d.text(
        (64, 568), "Nothing came back.", font=sans(34, True), fill=CORAL, anchor="lm"
    )
    return image


def alarms(env):
    image, d = blank(env, NIGHT)
    d.text((64, 86), "Alarms", font=sans(26, True), fill=GLOW, anchor="lm")
    for k, (when, note) in enumerate(env.schedule[-5:]):
        y = 130 + 96 * k
        d.rounded_rectangle(
            (64, y, WIDTH - 64, y + 82), 16, fill=PANEL, outline=MINT, width=2
        )
        d.text(
            (92, y + 28),
            wrap(when, sans(24, True), WIDTH - 190, 1)[0],
            font=sans(24, True),
            fill=MINT,
            anchor="lm",
        )
        d.text(
            (92, y + 58),
            wrap(note, sans(18), WIDTH - 190, 1)[0],
            font=sans(18),
            fill="#c9cdd6",
            anchor="lm",
        )
    return image


def asleep(env, text):
    image, d = blank(env, "#07080a")
    d.text(
        (64, 96),
        "The hub says aloud:",
        font=sans(18, True),
        fill="#7d8491",
        anchor="lm",
    )
    for k, line in enumerate(wrap(f"\u201c{text}\u201d", sans(28), WIDTH - 128, 9)):
        d.text((64, 150 + 40 * k), line, font=sans(28), fill=GLOW, anchor="lm")
    d.text(
        (64, 580),
        "Nobody answers. Sleeping until the next alarm.",
        font=sans(20),
        fill="#7d8491",
        anchor="lm",
    )
    return image


def refused(env, problem):
    image, d = blank(env, NIGHT)
    d.text((64, 110), "Could not do that", font=sans(34, True), fill=CORAL, anchor="lm")
    for k, line in enumerate(wrap(problem, sans(22), WIDTH - 128, 6)):
        d.text((64, 180 + 34 * k), line, font=sans(22), fill="#c9cdd6", anchor="lm")
    return image
