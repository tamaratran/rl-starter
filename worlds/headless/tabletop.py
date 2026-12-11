"""An orthographic camera on the tabletop simulations."""

from functools import lru_cache
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageColor, ImageDraw


@lru_cache(maxsize=12)
def surface(size):
    w, h = size
    y, x = np.ogrid[:h, :w]
    light = np.exp(
        -(((x - 0.39 * w) / (0.74 * w)) ** 2) - ((y - 0.36 * h) / (0.85 * h)) ** 2
    )
    grain = np.random.default_rng(5).normal(0, 0.65, size=(h, w))
    base = (29 + 17 * light + grain).astype("uint8")
    return Image.fromarray(np.stack((base, base, base + 1), axis=-1))


class Camera:
    def __init__(self, image, *, angled, scale, origin):
        self.draw = ImageDraw.Draw(image)
        self.scale = scale
        self.origin = origin
        self.angled = angled

    def xy(self, x, y, z=0):
        if self.angled:
            x, y = 0.92 * x - 0.39 * y, 0.24 * x + 0.57 * y - 0.79 * z
        return (self.origin[0] + x * self.scale, self.origin[1] + y * self.scale)

    def line(self, points, color, width=1):
        self.draw.line([self.xy(*p) for p in points], fill=color, width=width)

    def slab(self, x, y, z, w, d, h, color, *, bevel=0.04):
        r = min(bevel, w / 3, d / 3)
        rim = [
            (-w / 2 + r, -d / 2),
            (w / 2 - r, -d / 2),
            (w / 2, -d / 2 + r),
            (w / 2, d / 2 - r),
            (w / 2 - r, d / 2),
            (-w / 2 + r, d / 2),
            (-w / 2, d / 2 - r),
            (-w / 2, -d / 2 + r),
        ]
        self.extrude(x, y, z, rim, h, color)

    def disc(self, x, y, z, r, h, color):
        ring = [(r * cos(i * pi / 12), r * sin(i * pi / 12)) for i in range(24)]
        self.extrude(x, y, z, ring, h, color)

    def extrude(self, x, y, z, rim, h, color):
        top = [self.xy(x + a, y + b, z + h) for a, b in rim]
        if self.angled and h:
            base = [self.xy(x + a, y + b, z) for a, b in rim]
            for i, (bx, by) in enumerate(base):
                j = (i + 1) % len(base)
                dx, dy = base[j][0] - bx, base[j][1] - by
                if dx < 0:  # Sides facing the camera.
                    factor = 0.69 + 0.16 * dy / max(1, (dx * dx + dy * dy) ** 0.5)
                    fill = tuple(round(c * factor) for c in ImageColor.getrgb(color))
                    self.draw.polygon([base[i], base[j], top[j], top[i]], fill=fill)
        self.draw.polygon(top, fill=color)
