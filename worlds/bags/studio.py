"""Draw a Verelle handbag, authentic or not, and photograph it for a catalogue or a resale listing."""

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from worlds.fonts import sans, serif, typeface

SIDE = 720  # one photograph
S = 2  # drawn this many times larger, then shrunk
# The season's colours: coated canvas, its printed motifs, leather trim, thread.
COLOURS = {
    "chestnut": ("#4a3424", "#b58d55", "#c98f52", "#e8c35a"),
    "ink": ("#22262e", "#8d949e", "#1d1d1f", "#d9d9d9"),
    "bordeaux": ("#4d1f26", "#c79a86", "#7a2a2e", "#e9c9a0"),
    "forest": ("#23352b", "#9db08f", "#b98a55", "#ead79a"),
}
METALS = {
    "gold": ("#8a6a1f", "#d9b54a", "#fff0b0"),
    "pale gold": ("#97865a", "#d8cc9a", "#fffbe6"),
    "silver": ("#70757c", "#c4c9cf", "#ffffff"),
}
# What every authentic bag has. A fake differs from this in the ways listed for it.
GENUINE = {
    "word": "VERELLE",
    "tracking": 9,  # pixels between the letters of the stamp
    "face": "serif",
    "city": "PARIS",
    "stitches": 9,  # down each side of the front strap
    "tab": "round",
    "rivets": 2,  # on each handle tab
    "metal": "gold",
    "lock": "oval",
    "mark": "up",  # which way the V of the print points
    "petals": 4,
    "print": 0.0,  # how far the print sits off centre, in pattern repeats
    "thread": "season",
}


def hexed(color, by=1.0):
    return tuple(min(255, int(int(color[i : i + 2], 16) * by)) for i in (1, 3, 5))


def lattice(spec, canvas, motif):
    """One sheet of printed canvas, wider than the bag, with the print centred on it."""
    step = 46 * S
    size = 24 * step
    sheet = Image.new("RGB", (size, size), hexed(canvas))
    draw = ImageDraw.Draw(sheet)
    ink = hexed(motif)
    shift = spec["print"] * step
    for row in range(-1, 25):
        for col in range(-1, 26):
            x, y = size / 2 + (col - 12) * step + shift, row * step
            # The V, its point down when it reads the right way up.
            tip = 9 * S if spec["mark"] == "up" else -9 * S
            draw.line(
                [(x - 8 * S, y - tip), (x, y + tip), (x + 8 * S, y - tip)],
                fill=ink,
                width=3 * S,
                joint="curve",
            )
            draw.line(
                [(x - 11 * S, y - tip), (x - 5 * S, y - tip)], fill=ink, width=2 * S
            )
            draw.line(
                [(x + 5 * S, y - tip), (x + 11 * S, y - tip)], fill=ink, width=2 * S
            )
            # A flower in the middle of every four Vs.
            fx, fy = x + step / 2, y + step / 2
            for n in range(spec["petals"]):
                turn = 2 * np.pi * n / spec["petals"] - np.pi / 2
                px, py = fx + 6.5 * S * np.cos(turn), fy + 6.5 * S * np.sin(turn)
                draw.ellipse(
                    [px - 3.6 * S, py - 3.6 * S, px + 3.6 * S, py + 3.6 * S], fill=ink
                )
            draw.ellipse(
                [fx - 2 * S, fy - 2 * S, fx + 2 * S, fy + 2 * S], fill=hexed(canvas)
            )
    return sheet


def metal(draw, box, tones, round_=True):
    """A polished fitting: dark rim, bright body, a glint."""
    dark, mid, glint = (hexed(t) for t in tones)
    shape = draw.ellipse if round_ else draw.rectangle
    x0, y0, x1, y1 = box
    shape(box, fill=dark)
    rim = max(S, (x1 - x0) * 0.09)
    shape([x0 + rim, y0 + rim, x1 - rim, y1 - rim], fill=mid)
    draw.ellipse(
        [
            x0 + (x1 - x0) * 0.22,
            y0 + (y1 - y0) * 0.16,
            x0 + (x1 - x0) * 0.5,
            y0 + (y1 - y0) * 0.42,
        ],
        fill=glint,
    )


def stitch(draw, start, end, count, color):
    """A row of ``count`` stitches between two points."""
    (x0, y0), (x1, y1) = start, end
    for n in range(count):
        a, b = (n + 0.2) / count, (n + 0.8) / count
        draw.line(
            [
                (x0 + (x1 - x0) * a, y0 + (y1 - y0) * a),
                (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b),
            ],
            fill=color,
            width=2 * S,
        )


def stamp(spec, tones):
    """The foil stamp: the house name and city, pressed into the leather patch."""
    font = (
        typeface("DejaVuSerif.ttf", 21 * S) if spec["face"] == "serif" else sans(21 * S)
    )
    widths = [font.getlength(c) for c in spec["word"]]
    gap = spec["tracking"] * S
    wide = int(sum(widths) + gap * (len(widths) - 1))
    image = Image.new("RGBA", (wide + 8 * S, 52 * S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    for shift, color in ((S, hexed(tones[0], 0.5)), (0, hexed(tones[1]))):
        x = 4 * S
        for letter, width in zip(spec["word"], widths, strict=True):
            draw.text((x + shift, 2 * S + shift), letter, font=font, fill=color)
            x += width + gap
        small = serif(10 * S) if spec["face"] == "serif" else sans(10 * S)
        draw.text(
            (image.width / 2 + shift, 41 * S + shift),
            "  ".join(spec["city"]),
            anchor="mm",
            font=small,
            fill=color,
        )
    return image


def raised(layer, lift, depth):
    """Light a flat layer as a raised piece: bright where its edge faces the lamp, and its shadow."""
    alpha = (
        np.asarray(
            layer.getchannel("A").filter(ImageFilter.GaussianBlur(lift)), np.float32
        )
        / 255
    )
    down, across = np.gradient(alpha)
    bevel = 1 - depth * lift * (across * 0.6 + down * 0.8)  # lamp up and to the left
    pixels = np.asarray(layer, np.float32)
    pixels[..., :3] = (pixels[..., :3] * bevel[..., None]).clip(0, 255)
    lit = Image.fromarray(pixels.astype(np.uint8))
    shadow = ImageChops.offset(layer.getchannel("A"), int(lift * 0.8), int(lift * 1.3))
    shadow = shadow.filter(ImageFilter.GaussianBlur(lift * 1.2)).point(
        lambda a: a * 0.5
    )
    return lit, shadow


def bag(spec, season, droop=0.0):
    """The bag from the front on a clear background, ``SIDE * S`` pixels square."""
    canvas, motif, leather, thread = COLOURS[season]
    if spec["thread"] != "season":
        thread = spec["thread"]
    tones = METALS[spec["metal"]]
    size, top = SIDE * S, 250
    u = lambda *v: tuple(n * S for n in v)
    clear = lambda: Image.new("RGBA", (size, size), (0, 0, 0, 0))
    hide, deep, cord = hexed(leather), hexed(leather, 0.6), hexed(thread)

    behind = clear()  # the back handle
    ImageDraw.Draw(behind).arc(
        u(232, top - 178 + droop, 508, top + 120),
        180,
        360,
        fill=hexed(leather, 0.6),
        width=15 * S,
    )

    body = Image.new("L", (size, size), 0)
    ImageDraw.Draw(body).polygon(u(118, top, 602, top, 640, 590, 80, 590), fill=255)
    ImageDraw.Draw(body).rounded_rectangle(u(80, 520, 640, 628), 44 * S, fill=255)
    sheet = lattice(spec, canvas, motif)
    left, up = (sheet.width - size) // 2, (sheet.height - size) // 2 - 9 * S
    cloth = clear()
    cloth.paste(sheet.crop((left, up, left + size, up + size)), (0, 0), body)

    trim = clear()  # every piece of leather
    draw = ImageDraw.Draw(trim)
    draw.rounded_rectangle(u(80, 566, 640, 628), 44 * S, fill=hide)  # the base
    draw.rectangle(u(84, 566, 636, 584), fill=hide)
    draw.polygon(
        u(112, top - 4, 608, top - 4, 611, top + 26, 109, top + 26), fill=hide
    )  # the top band
    draw.arc(
        u(206, top - 190 + droop, 514, top + 150), 180, 360, fill=hide, width=17 * S
    )
    for x in (214, 506):
        if spec["tab"] == "round":
            draw.rounded_rectangle(
                u(x - 21, top - 26, x + 21, top + 62), 20 * S, fill=hide
            )
        else:
            draw.polygon(
                u(
                    x - 21,
                    top - 26,
                    x + 21,
                    top - 26,
                    x + 21,
                    top + 34,
                    x,
                    top + 64,
                    x - 21,
                    top + 34,
                ),
                fill=hide,
            )
    draw.rounded_rectangle(
        u(332, top - 6, 388, top + 170), 6 * S, fill=hide
    )  # the front strap
    draw.rounded_rectangle(
        u(238, top + 196, 482, top + 262), 8 * S, fill=hide
    )  # the stamped patch
    trim, cast = raised(trim, 3 * S, 0.9)
    draw = ImageDraw.Draw(trim)
    stitch(draw, u(96, 574), u(624, 574), 44, cord)
    stitch(draw, u(116, top + 19), u(604, top + 19), 40, cord)
    draw.line(u(118, top + 4, 602, top + 4), fill=deep, width=3 * S)  # the zip
    for x in range(124, 600, 6):
        draw.line(u(x, top + 1, x, top + 7), fill=hexed(tones[1]), width=S)
    for x in (214, 506):
        stitch(draw, u(x - 15, top - 14), u(x - 15, top + 32), 6, cord)
        stitch(draw, u(x + 15, top - 14), u(x + 15, top + 32), 6, cord)
    for x in (339, 381):
        stitch(draw, u(x, top + 30), u(x, top + 164), spec["stitches"], cord)
    for y in (top + 202, top + 256):
        stitch(draw, u(244, y), u(476, y), 22, cord)
    mark = stamp(spec, tones)
    trim.alpha_composite(mark, (int(360 * S - mark.width / 2), (top + 205) * S))

    fittings = clear()
    draw = ImageDraw.Draw(fittings)
    for x in (214, 506):
        for n in range(spec["rivets"]):
            y = top + 4 + (n - (spec["rivets"] - 1) / 2) * 24
            metal(draw, u(x - 6, y - 6, x + 6, y + 6), tones)
    lock = (
        u(330, top + 86, 390, top + 126)
        if spec["lock"] == "oval"
        else u(338, top + 84, 382, top + 128)
    )
    metal(draw, lock, tones)
    x, y = (lock[0] + lock[2]) / 2, (lock[1] + lock[3]) / 2
    draw.rounded_rectangle(
        [x - 5 * S, y - 13 * S, x + 5 * S, y + 13 * S], 4 * S, fill=hexed(tones[0])
    )
    draw.rounded_rectangle(
        [x - 3 * S, y - 11 * S, x + 3 * S, y + 11 * S], 3 * S, fill=hexed(tones[1])
    )
    fittings, glint = raised(fittings, 2 * S, 0.5)

    # The body is round: darker toward its sides and base, with a sheen across the shoulder.
    xs = np.linspace(-1, 1, size)[None, :]
    ys = np.linspace(0, 1, size)[:, None]
    form = (1.1 - 0.42 * np.abs(xs / 0.8) ** 2.4).clip(0.45, 2) * (1.02 - 0.25 * ys**2)
    form = form + 0.16 * np.exp(-(((ys - 0.44) / 0.05) ** 2)) * (1 - np.abs(xs))
    rng = np.random.default_rng(7)
    pebble = np.asarray(
        Image.fromarray(rng.integers(0, 255, (size // 3, size // 3), np.uint8)).resize(
            (size, size), Image.Resampling.BICUBIC
        ),
        np.float32,
    )
    grain = 1 + 0.07 * (pebble / 255 - 0.5) + rng.normal(0, 0.02, (size, size))
    image = behind
    for layer, shadow in ((cloth, None), (trim, cast), (fittings, glint)):
        if shadow is not None:
            dark = Image.composite(
                Image.new("RGBA", (size, size), (0, 0, 0, 255)), clear(), shadow
            )
            image = Image.alpha_composite(
                image, Image.composite(dark, clear(), image.getchannel("A"))
            )
        image = Image.alpha_composite(image, layer)
    pixels = np.asarray(image, np.float32)
    pixels[..., :3] = (pixels[..., :3] * (form * grain)[..., None]).clip(0, 255)
    return Image.fromarray(pixels.astype(np.uint8))


def photograph(spec, season, look):
    """One listing photo: the bag on a surface, lit, turned and framed as the seller took it."""
    size = SIDE * S
    item = bag(spec, season, look["droop"])
    item = item.rotate(look["turn"], resample=Image.Resampling.BICUBIC)
    scale = look["scale"]
    item = item.resize((int(size * scale),) * 2, Image.Resampling.LANCZOS)
    xs = np.linspace(-1, 1, size)[None, :]
    ys = np.linspace(-1, 1, size)[:, None]
    ground = np.array(hexed(look["ground"]), np.float32)
    fall = 1.06 - 0.3 * (xs**2 + ys**2) - 0.1 * ys
    weave = (
        1
        + 0.02
        * np.sin(np.arange(size) * look["weave"])[None, :]
        * np.sin(np.arange(size) * look["weave"])[:, None]
    )
    scene = Image.fromarray(
        (ground * (fall * weave)[..., None]).clip(0, 255).astype(np.uint8)
    ).convert("RGBA")
    at = (
        int((size - item.width) / 2 + look["x"] * S),
        int((size - item.height) / 2 + look["y"] * S),
    )
    shadow = Image.new("L", (size, size), 0)
    shadow.paste(
        item.getchannel("A").point(lambda a: a * 0.55), (at[0] + 10 * S, at[1] + 16 * S)
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(14 * S))
    scene = Image.composite(
        Image.new("RGBA", (size, size), (20, 16, 12, 255)), scene, shadow
    )
    scene.alpha_composite(item, at)
    shot = scene.convert("RGB").resize((SIDE, SIDE), Image.Resampling.LANCZOS)
    pixels = np.asarray(shot, np.float32) * look["light"] * np.array(look["cast"])
    pixels += np.random.default_rng(look["grain"]).normal(0, 2.2, pixels.shape)
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8))


def label(shot, words):
    """A caption strip along the top of a photograph."""
    draw = ImageDraw.Draw(shot)
    draw.rectangle([0, 0, SIDE, 44], fill="#141414")
    draw.text(
        (SIDE / 2, 22), words, anchor="mm", font=sans(20, bold=True), fill="#f4f3ee"
    )
    return shot


CATALOGUE = {
    "turn": 0.0,
    "scale": 1.0,
    "x": 0,
    "y": 10,
    "droop": 0.0,
    "ground": "#d9d6d0",
    "weave": 0.0,
    "light": 1.0,
    "cast": (1, 1, 1),
    "grain": 0,
}
