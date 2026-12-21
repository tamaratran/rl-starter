"""Draw what the hub's screen shows: its home screen, the weather, and the web."""

from math import cos, pi, sin

from PIL import Image, ImageDraw

from worlds.fonts import sans, typeface

from .pages import long

WIDTH, HEIGHT = 1024, 640
INK, SOFT, LINE, PAPER = "#16181d", "#646b78", "#dfe2e7", "#ffffff"
NIGHT, PANEL, GLOW, AMBER, CORAL, MINT = (
    "#101216", "#1b1e25", "#f4f3ee", "#f5a524", "#f87171", "#6ee7b7",
)  # fmt: skip
LINK = "#1f5fbf"
BAR, CHROME = 34, 46  # the hub's status strip, then the browser's address row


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
    image, d = blank(env, PAPER)
    d.rectangle((0, BAR, WIDTH, BAR + CHROME), fill="#e9ebef")
    d.rounded_rectangle(
        (16, BAR + 8, WIDTH - 16, BAR + CHROME - 8), 15, fill=PAPER, outline="#cfd3da"
    )
    d.text((34, BAR + CHROME / 2), address, font=mono(16), fill=INK, anchor="lm")
    return image, d


def stamp(page):
    return "Updated automatically" if page["date"] is None else long(page["date"])


def results(env, query, hits):
    image, d = browser(env, f"search: {query}"[:90])
    y = BAR + CHROME + 26
    d.text((40, y), f"{len(hits)} results", font=sans(16), fill=SOFT, anchor="lm")
    y += 30
    for url in hits[:5]:
        page = env.pages[url]
        title = f"{page['site']} - {page['title']}"
        d.text(
            (40, y),
            wrap(title, sans(24, True), WIDTH - 80, 1)[0],
            font=sans(24, True),
            fill=LINK,
            anchor="lm",
        )
        d.text((40, y + 30), url, font=mono(17), fill="#1c7c43", anchor="lm")
        d.text((40, y + 56), stamp(page), font=sans(17), fill=SOFT, anchor="lm")
        y += 100
    if not hits:
        d.text((40, y + 20), "Nothing matched.", font=sans(26), fill=INK, anchor="lm")
    return image


def site(env, url, extra=()):
    """A web page: masthead, headline, when it last changed, then its text."""
    page = env.pages[url]
    image, d = browser(env, url)
    top = BAR + CHROME
    d.rectangle((0, top, WIDTH, top + 54), fill=page["colour"])
    d.text((40, top + 27), page["site"], font=sans(26, True), fill=PAPER, anchor="lm")
    y = top + 82
    for line in wrap(page["title"], sans(32, True), WIDTH - 80, 2):
        d.text((40, y), line, font=sans(32, True), fill=INK, anchor="lm")
        y += 42
    d.text((40, y), stamp(page), font=sans(18, True), fill=SOFT, anchor="lm")
    y += 22
    d.line((40, y, WIDTH - 40, y), fill=LINE, width=2)
    y += 26
    for paragraph in [*page["body"], *extra]:
        address = paragraph.startswith("  ")
        font = mono(17) if address else sans(21)
        for line in wrap(
            paragraph.strip(), font, WIDTH - 110 if address else WIDTH - 80
        ):
            if y > HEIGHT - 16:
                return image
            d.text(
                (70 if address else 40, y),
                line,
                font=font,
                fill=LINK if address else INK,
                anchor="lm",
            )
            y += 30
        y += 2 if address else 10
    return image


def missing(env, url):
    image, d = browser(env, url[:90])
    d.text(
        (WIDTH / 2, 300),
        "This page did not load.",
        font=sans(34, True),
        fill=INK,
        anchor="mm",
    )
    d.text(
        (WIDTH / 2, 350),
        "Check the address, or search for it.",
        font=sans(20),
        fill=SOFT,
        anchor="mm",
    )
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
