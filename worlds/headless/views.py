"""Two adjacent camera feeds and small, legible edge overlays."""

from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont, ImageOps

FRAME = (960, 540)
DARK = "#242527"
INK = "#f4f3ee"
AMBER = "#ff9b58"


@lru_cache
def font(size, bold=False):
    try:
        return ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
        )
    except OSError:
        return ImageFont.load_default(size=size)


def split_at(width):
    return round(width * 0.427)


def chip(img, x, y, label, *, right=False, color=INK, size=19):
    """Draw a content-sized, contrast-backed label; x may be its right edge."""
    face = font(size)
    width = round(face.getlength(label)) + 20
    x = x - width if right else x
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(
        (x, y, x + width, y + size + 13), radius=6, fill="#171819", outline="#454649"
    )
    d.text((x + 10, y + (size + 13) // 2), label, anchor="lm", font=face, fill=color)


def fit_view(image, size, background):
    panel = Image.new("RGB", size, background)
    scaled = ImageOps.contain(image, size, method=Image.Resampling.LANCZOS)
    panel.paste(scaled, ((size[0] - scaled.width) // 2, (size[1] - scaled.height) // 2))
    return panel


def paired(left, right, size=FRAME):
    w, h = size
    cut = split_at(w)
    frame = Image.new("RGB", size, "#111213")
    for x, width, pic in ((0, cut, left), (cut + 2, w - cut - 2, right)):
        panel = fit_view(pic, (width, h), DARK)
        frame.paste(panel, (x, 0))
    return frame
