"""Typefaces shared by the image observations and replay renderer."""

from functools import lru_cache
from pathlib import Path

from PIL import ImageFont


@lru_cache
def typeface(name, size):
    return ImageFont.truetype(Path(__file__).with_name(name), size)


def sans(size, bold=False):
    return typeface("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def serif(size):
    return typeface("DejaVuSerif.ttf", size)
