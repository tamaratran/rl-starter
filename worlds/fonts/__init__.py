"""Typefaces shared by the image observations and replay renderer."""

from functools import lru_cache
from pathlib import Path

from PIL import ImageFont


@lru_cache
def typeface(name, size):
    return ImageFont.truetype(Path(__file__).with_name(name), size)


def sans(size, bold=False):
    return typeface("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


@lru_cache
def serif(size):
    """Laid out the same on every Pillow build: EyeRead's pages depend on each word's width."""
    path = Path(__file__).with_name("DejaVuSerif.ttf")
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)
