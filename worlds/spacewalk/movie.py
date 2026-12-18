"""Station and tracking cameras project the same EVA onto an orbital backdrop."""

from functools import lru_cache
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw

from worlds.headless.views import AMBER, FRAME, font, split_at

from . import ACTIONS
from .scene import COLS, ROWS


@lru_cache(maxsize=2)
def orbit(size, tracking):
    """A seeded cloud layer follows the curvature of the illuminated limb."""
    w, h = size
    rng = np.random.default_rng(80 + int(tracking))
    y, x = np.ogrid[:h, :w]
    radius = w * (2.9 if tracking else 3.7)
    depth = radius - np.hypot(
        x - w * 0.76, y - (radius + h * (0.69 if tracking else 0.91))
    )
    sky = np.zeros((h, w, 3)) + np.array([7, 12, 21])
    glow = np.exp(-np.abs(depth) / 8)
    sky += glow[:, :, None] * np.array([44, 94, 133])
    cloud = np.zeros((h, w))
    for scale, amp in ((15, 0.50), (42, 0.28), (97, 0.15), (200, 0.07)):
        field = Image.fromarray(
            rng.integers(0, 256, (max(5, scale // 3), scale), dtype=np.uint8)
        )
        cloud += amp * np.asarray(field.resize((w, h), Image.Resampling.BICUBIC)) / 255
    cloud = np.clip((cloud + 0.07 * np.sin(x / 70 + y / 17) - 0.41) * 4, 0, 1)
    haze = np.exp(-np.maximum(0, depth) / 12)[:, :, None]
    ocean = np.array([36, 77, 110]) + cloud[:, :, None] * np.array([115, 117, 115])
    earth = ocean * (1 - haze) + np.array([164, 208, 226]) * haze
    im = Image.fromarray(
        np.clip(np.where((depth >= 0)[:, :, None], earth, sky), 0, 255).astype("uint8")
    )
    draw = ImageDraw.Draw(im)
    for _ in range(w // 2):
        px = int(rng.integers(w))
        py = int(rng.integers(h))
        if depth[py, px] < -15:
            v = int(rng.integers(65, 180))
            draw.point((px, py), fill=(v, v, min(255, v + 16)))
    return im


class View:
    def __init__(self, size, position, tracking):
        self.tracking = tracking
        self.im = orbit(size, tracking).copy()
        self.d = ImageDraw.Draw(self.im)
        w, h = size
        self.scale = 77 if tracking else min(w / (COLS + 1), h / (ROWS + 2))
        self.center = position if tracking else ((COLS - 1) / 2, (ROWS - 1) / 2)
        self.origin = (w * 0.50, h * 0.52)

    def point(self, x, y, z=0):
        x, y = x - self.center[0], y - self.center[1]
        if self.tracking:
            x, y = 0.94 * x - 0.32 * y, 0.23 * x + 0.75 * y - 0.45 * z
        return self.origin[0] + self.scale * x, self.origin[1] + self.scale * y

    def line(self, a, b, color, width=1):
        self.d.line([self.point(*a), self.point(*b)], fill=color, width=width)

    def plate(self, x, y, w, h, fill, outline=None):
        self.d.polygon(
            [
                self.point(x + dx * w / 2, y + dy * h / 2)
                for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ],
            fill=fill,
            outline=outline,
        )

    def spot(self, x, y, r, color):
        u, v = self.point(x, y)
        s = r * self.scale
        self.d.ellipse((u - s, v - s, u + s, v + s), fill=color)


def station(view, env):
    v = view
    # Solar wings with copper bus bars and individual photovoltaic cells.
    for col in (4.15, 5.85):
        for side in (-1, 1):
            cy = 3 + side * 2.2
            v.plate(col, cy, 1.32, 3.5, "#233f69", "#c1a76e")
            for i in range(1, 4):
                x = col - 0.66 + i * 0.33
                v.line((x, cy - 1.73), (x, cy + 1.73), "#7484a1")
            for i in range(1, 10):
                y = cy - 1.75 + i * 0.35
                v.line((col - 0.65, y), (col + 0.65, y), "#6b7791")
            v.line((col, cy - 1.75), (col, cy + 1.75), "#bb975e", 2)
    # Truss and supports terminate at the two seeded worksites.
    v.plate(5, 3, 9.2, 0.48, "#404b53", "#a7adb2")
    for i in range(9):
        v.line((i + 0.50, 2.78), (i + 1.45, 3.22), "#abb3b6", 2)
        v.line((i + 0.50, 3.22), (i + 1.45, 2.78), "#737f87", 2)
    for x, y in (env.airlock, env.panel):
        v.line((x, 3), (x, y), "#74818c", max(2, int(v.scale * 0.18)))
    # Pressure vessel with insulation seams, a round hatch and yellow handrails.
    ax, ay = env.airlock
    for i in range(12):
        offset = (i - 5.5) / 12
        bright = int(110 + 101 * cos(pi * (offset + 0.10)))
        v.plate(
            ax, ay + offset * 1.25, 2.35, 0.12, (bright, bright, min(255, bright + 3))
        )
    for dx in (-0.98, -0.75, 0.74, 0.97):
        v.line(
            (ax + dx, ay - 0.60),
            (ax + dx, ay + 0.60),
            "#77828a",
            max(1, int(v.scale * 0.042)),
        )
    v.spot(ax, ay, 0.49, "#586773")
    v.spot(ax, ay, 0.38, "#b4c0c4")
    v.spot(ax, ay, 0.22, "#414e58")
    v.line((ax - 0.14, ay), (ax + 0.14, ay), "#c0c7c7", 2)
    v.line((ax - 0.7, ay + 0.69), (ax + 0.7, ay + 0.69), "#d4a157", 3)
    px, py = env.panel
    v.plate(px, py, 1.28, 1.05, "#7a7870", "#d1c7a5")
    v.plate(px, py, 0.99, 0.79, "#303d4c", "#98a0a4")
    for row in range(3):
        v.plate(px - 0.1, py - 0.23 + row * 0.22, 0.59, 0.13, "#909da2")
    v.spot(px + 0.34, py - 0.22, 0.075, "#78e4ae" if env.repaired else AMBER)
    for ox, oy in getattr(env, "obstacles", ()):
        v.plate(ox, oy, 0.86, 0.86, "#b8443d", "#5e1f1c")
        v.line((ox - 0.34, oy - 0.34), (ox + 0.34, oy + 0.34), "#e8986b", 2)
        v.line((ox - 0.34, oy + 0.34), (ox + 0.34, oy - 0.34), "#e8986b", 2)
    tx, ty = env.target
    for sx in (-1, 1):
        for sy in (-1, 1):
            v.line(
                (tx + sx * 0.64, ty + sy * 0.58),
                (tx + sx * 0.82, ty + sy * 0.58),
                AMBER,
                2,
            )
            v.line(
                (tx + sx * 0.82, ty + sy * 0.58),
                (tx + sx * 0.82, ty + sy * 0.40),
                AMBER,
                2,
            )


def astronaut(view, env, position, action):
    u, v = view.point(*position, 0.40)
    ax, ay = view.point(*env.airlock)
    # Slack tether to the actual airlock attachment point.
    cord = []
    for t in np.linspace(0, 1, 25):
        cord.append(
            (ax + (u - ax) * t, ay + (v - ay) * t + sin(pi * t) * view.scale * 0.48)
        )
    view.d.line(cord, fill="#bdb49b", width=2)
    if env.reason == "back inside":
        return
    s = view.scale * (0.039 if view.tracking else 0.035)

    def box(x1, y1, x2, y2):
        return (u + x1 * s, v + y1 * s, u + x2 * s, v + y2 * s)

    def limb(x1, y1, x2, y2, width, color):
        view.d.line(box(x1, y1, x2, y2), fill=color, width=max(1, round(s * width)))

    d = view.d
    if action in ("left", "right", "up", "down"):
        jet = {"left": (1, 0), "right": (-1, 0), "up": (0, 1), "down": (0, -1)}[action]
        dx, dy = jet
        d.polygon(
            [
                (u + (dx * 4 - dy * 2) * s, v + (dy * 4 + dx * 2) * s),
                (u + dx * 16 * s, v + dy * 16 * s),
                (u + (dx * 4 + dy * 2) * s, v + (dy * 4 - dx * 2) * s),
            ],
            fill="#7dc1db",
        )
    # Life support pack, boots, gloves, helmet and a gold-coated visor.
    d.rounded_rectangle(
        box(-8, -5, 6, 9), radius=max(1, int(s)), fill="#9ba9ac", outline="#5c6a72"
    )
    for side in (-1, 1):
        limb(side * 3, 5, side * 5, 13, 4.4, "#d4dad9")
        limb(side * 5, 13, side * 7, 13, 3, "#7b8689")
        limb(side * 4, -2, side * 8, 2, 3.8, "#e3e5de")
        limb(side * 8, 2, side * 10, -1, 3.1, "#d3d8d5")
        limb(side * 5, 0, side * 6, 1, 2.4, "#c06c58")
    d.rounded_rectangle(
        box(-4.5, -4.5, 5, 7), radius=max(1, int(s * 2)), fill="#e5e7df"
    )
    d.rectangle(box(-3, 0, 2.7, 3.9), fill="#9ca8ab")
    d.ellipse(box(-5.5, -13, 5.7, -2.2), fill="#d7dcda", outline="#849299")
    d.ellipse(box(-4.2, -11.4, 4.4, -4.3), fill="#ad895b")
    d.arc(box(-3.8, -10.8, 3.8, -4.8), 184, 285, fill="#f0d9a1", width=max(1, int(s)))


def frame(env, position, action):
    w, h = FRAME
    cut = split_at(w)
    out = Image.new("RGB", FRAME, "#121417")
    for x, width, tracking in ((0, cut, False), (cut + 2, w - cut - 2, True)):
        view = View((width, h), position, tracking)
        station(view, env)
        astronaut(view, env, position, action)
        if not tracking:
            for (px, py), label in (
                (env.airlock, "AIRLOCK"),
                (env.panel, "SERVICE PANEL"),
            ):
                u, v = view.point(px, py + 0.84)
                view.d.text(
                    (u, v),
                    label,
                    fill="#ecede9",
                    anchor="mt",
                    font=font(13, True),
                    stroke_width=2,
                    stroke_fill="#17212d",
                )
        out.paste(view.im, (x, 0))
    return out


def frames(env, step, action):
    control = ACTIONS[action] if step else None
    label = control.title() if step else "Egress"
    if control == "latch" and env.position == env.panel and env.repaired:
        label = "Panel repaired"
    progress = (
        "Return" if env.repaired else "Repair"
    ) + f"   ·   O₂ {env.oxygen}   ·   N₂ {getattr(env, 'propellant', 0)}"
    # Position is integrated by precisely one velocity tick. The safety reel
    # stops the suit at its last valid position, with zero velocity.
    vx, vy = env.velocity
    phases = (0.25, 0.5, 0.75, 1.0) if vx or vy else (1.0,)
    hold = 1 if vx or vy else 4
    if not step:
        hold = 12
    for phase in phases:
        position = (
            env.position[0] - vx * (1 - phase),
            env.position[1] - vy * (1 - phase),
        )
        yield (
            frame(env, position, control),
            label,
            progress,
            hold,
        )
