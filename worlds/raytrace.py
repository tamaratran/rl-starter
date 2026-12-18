"""A small ray tracer for photographs of hard-edged puzzles on a wooden table in a lit room."""

from dataclasses import dataclass

import numpy as np
from PIL import Image

LAMP = np.array(
    [-4.5, 7.0, 4.0], np.float32
)  # middle of the window that lights the room
KEY, FILL = 1.25, 0.3
EPS = 1e-4


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def convex(origin, way, normals, offsets):
    """Where rays enter one convex piece: distance (inf on a miss) and the side they enter by."""
    slope = way @ normals.T
    gap = offsets - origin @ normals.T
    with np.errstate(divide="ignore", invalid="ignore"):
        reach = gap / slope
    enter = np.where(slope < -1e-9, reach, -np.inf)
    leave = np.where(slope > 1e-9, reach, np.inf).min(axis=1)
    side = enter.argmax(axis=1)
    enter = enter.max(axis=1)
    outside = ((np.abs(slope) <= 1e-9) & (gap < 0)).any(axis=1)
    hit = (enter < leave) & (enter > EPS) & ~outside
    return np.where(hit, enter, np.inf).astype(np.float32), side


def toward_ball(origin, way, middle, radius):
    """Which rays pass through a ball."""
    off = middle - origin
    along = np.einsum("ij,ij->i", off, way)
    return (np.einsum("ij,ij->i", off, off) - along**2 < radius**2) & (along > -radius)


def nearest(origin, way, pieces):
    """The first piece each ray meets: distance, piece and side."""
    best = np.full(len(way), np.inf, np.float32)
    piece = np.zeros(len(way), np.int32)
    side = np.zeros(len(way), np.int32)
    middles = np.array([p[2] for p in pieces])
    middle = (middles.min(axis=0) + middles.max(axis=0)) / 2
    radius = max(np.linalg.norm(p[2] - middle) + p[3] for p in pieces)
    rows = np.flatnonzero(toward_ball(origin, way, middle, radius))
    origin, way = origin[rows], way[rows]
    for n, (normals, offsets, middle, radius) in enumerate(pieces):
        some = np.flatnonzero(toward_ball(origin, way, middle, radius))
        reach, by = convex(origin[some], way[some], normals, offsets)
        closer = reach < best[rows[some]]
        where = rows[some[closer]]
        best[where], piece[where], side[where] = reach[closer], n, by[closer]
    return best, piece, side


def room(way):
    """What a ray sees when it leaves the table: walls, ceiling, a bright window, a shelf."""
    up = way[:, 1]
    turn = np.arctan2(way[:, 0], way[:, 2])
    color = np.outer(0.34 + 0.22 * np.clip(up, -0.2, 1), (1.0, 0.97, 0.92))
    color[up > 0.8] = (0.62, 0.62, 0.6)  # ceiling
    shelf = (np.abs(turn - 2.2) < 0.5) & (up > -0.05) & (up < 0.35)
    color[shelf] = (0.16, 0.11, 0.08)
    door = (np.abs(turn + 2.4) < 0.25) & (up < 0.6)
    color[door] = (0.24, 0.26, 0.3)
    toward = unit(LAMP)
    across = unit(np.cross(toward, (0, 1, 0)))
    along = np.cross(across, toward)
    facing = way @ toward
    pane = (
        (facing > 0)
        & (np.abs(way @ across) < 0.2 * facing)
        & (np.abs(way @ along) < 0.28 * facing)
    )
    color[pane] = (9.0, 8.8, 8.4)
    bar = pane & (
        (np.abs(way @ across) < 0.012 * facing) | (np.abs(way @ along) < 0.012 * facing)
    )
    color[bar] = (0.5, 0.5, 0.5)
    lamp = way @ unit((5.0, 3.0, 2.0)) > 0.985  # a small warm lamp on the other side
    color[lamp] = (3.0, 2.4, 1.6)
    return color.astype(np.float32)


def wood(at):
    """The table top's colour at points on it: planks with grain running away from the camera."""
    x, z = at[:, 0] + 37.3, at[:, 2] + 11.1
    plank = np.floor(x / 1.9)
    tone = 0.82 + 0.18 * np.modf(np.sin(plank * 12.9898) * 43758.5453 + 1e4)[0]
    drift = z * 0.9 + plank * 7.7
    grain = np.sin(
        x * 46 + 3.1 * np.sin(drift * 0.8) + 1.3 * np.sin(drift * 2.9 + plank)
    )
    fine = np.sin(x * 190 + 2 * np.sin(z * 1.7 + plank * 3))
    tone = tone * (0.93 + 0.05 * grain + 0.02 * fine)
    seam = np.abs(np.modf(x / 1.9)[0] - 0.5) > 0.492
    tone = np.where(seam, tone * 0.45, tone)
    return (np.outer(tone, (0.33, 0.17, 0.085))).astype(np.float32)


@dataclass
class Camera:
    at: tuple
    look: tuple = (0, 0, 0)
    zoom: float = 2.4  # focal length in picture heights

    def rays(self, width, height):
        toward = unit(np.subtract(self.look, self.at))
        right = unit(np.cross(toward, (0, 1, 0)))
        up = np.cross(right, toward)
        xs, ys = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
        way = (
            toward * self.zoom
            + np.outer((xs.ravel() - width / 2) / height, right)
            - np.outer((ys.ravel() - height / 2) / height, up)
        )
        return np.asarray(self.at, np.float32), unit(way)


def lit(origin, pieces, samples):
    """How much of the window each point sees past the pieces, from 0 to 1."""
    seen = np.zeros(len(origin), np.float32)
    rng = np.random.default_rng(len(origin))
    toward = unit(LAMP)
    across = unit(np.cross(toward, (0, 1, 0)))
    along = np.cross(across, toward)
    side = int(np.ceil(np.sqrt(samples)))
    for n in range(side * side):
        # One ray to each pane of the window, at a different spot in it for every point.
        spot = (
            np.array(divmod(n, side)) + rng.random((len(origin), 2), np.float32)
        ) / side * 2 - 1
        aim = LAMP + 1.5 * (spot[:, :1] * across + spot[:, 1:] * along)
        seen += nearest(origin, unit(aim - origin), pieces)[0] == np.inf
    return seen / side**2


def photograph(pieces, surface, camera, floor, size, sharp=2, soft=9):
    """One picture. ``pieces`` are (normals, offsets) of convex solids resting on the table.

    ``surface(piece, side, at)`` gives each hit point its colour, how mirror-like it is
    from 0 to 1, and its normal, which may lean to round an edge off.
    """
    width, height = size[0] * sharp, size[1] * sharp
    eye, way = camera.rays(width, height)
    origin = np.broadcast_to(eye, way.shape).copy()
    color = room(way)
    sun = unit(LAMP)

    def table(start, toward):
        with np.errstate(divide="ignore"):
            reach = (floor - start[:, 1]) / toward[:, 1]
        return np.where((toward[:, 1] < -1e-6) & (reach > EPS), reach, np.inf).astype(
            np.float32
        )

    reach, piece, side = nearest(origin, way, pieces)
    ground = table(origin, way)
    on_table = np.flatnonzero(ground < reach)
    if len(on_table):
        at = origin[on_table] + way[on_table] * ground[on_table, None]
        shade = lit(at, pieces, soft)
        # A touch of polish: the table mirrors the room faintly, more at a glancing angle.
        bounce = way[on_table] * (1, -1, 1)
        far, who, by = nearest(at, bounce, pieces)
        sheen = 0.03 + 0.25 * (1 - np.abs(way[on_table, 1])) ** 4
        mirrored = np.where((far < np.inf)[:, None], 0.05, room(bounce).clip(0, 1.5))
        base = wood(at) * (FILL + KEY * sun[1] * shade)[:, None]
        color[on_table] = base * (1 - sheen[:, None]) + mirrored * sheen[:, None]
    on_piece = np.flatnonzero(reach < ground)
    if len(on_piece):
        at = origin[on_piece] + way[on_piece] * reach[on_piece, None]
        paint, shine, normal = surface(piece[on_piece], side[on_piece], at)
        shade = lit(at + normal * 1e-3, pieces, 4)
        glow = (
            FILL * (0.75 + 0.25 * normal[:, 1])
            + KEY * np.clip(normal @ sun, 0, None) * shade
        )
        matte = paint * glow[:, None]
        bounce = (
            way[on_piece]
            - 2 * np.sum(way[on_piece] * normal, axis=1, keepdims=True) * normal
        )
        start = at + normal * 1e-3
        far, who, by = nearest(start, bounce, pieces)
        ground = table(start, bounce)
        seen = room(bounce)
        hits = np.flatnonzero(ground < far)
        if len(hits):
            spot = start[hits] + bounce[hits] * ground[hits, None]
            seen[hits] = (
                wood(spot) * (FILL + KEY * sun[1] * lit(spot, pieces, 2))[:, None]
            )
        hits = np.flatnonzero(far < ground)
        if len(hits):
            spot = start[hits] + bounce[hits] * far[hits, None]
            tint, gloss, lean = surface(who[hits], by[hits], spot)
            deeper = (
                bounce[hits]
                - 2 * np.sum(bounce[hits] * lean, axis=1, keepdims=True) * lean
            )
            again = np.where(
                (deeper[:, 1] < 0)[:, None], wood(spot + deeper * 2) * 0.9, room(deeper)
            )
            flat = tint * (FILL + KEY * 0.5 * np.clip(lean @ sun, 0, None))[:, None]
            seen[hits] = flat * (1 - gloss[:, None]) + again * gloss[:, None]
        # Everything shines more at a glancing angle.
        graze = (1 - np.clip(-np.sum(way[on_piece] * normal, axis=1), 0, 1)) ** 5
        shine = shine + (1 - shine) * graze * 0.6
        color[on_piece] = matte * (1 - shine[:, None]) + seen * shine[:, None]
    color = np.clip(color, 0, None)
    color = 1 - np.exp(-1.25 * color)  # roll the highlights off like film
    pixels = (255 * color ** (1 / 2.2)).astype(np.uint8).reshape(height, width, 3)
    return Image.fromarray(pixels).resize(size, Image.Resampling.LANCZOS)


def box(low, high, turn=None):
    """Normals and offsets of a box between two corners, turned about the origin."""
    turn = np.eye(3) if turn is None else np.asarray(turn)
    normals = np.vstack(
        [turn[:, 0], turn[:, 1], turn[:, 2], -turn[:, 0], -turn[:, 1], -turn[:, 2]]
    )
    offsets = np.concatenate([np.asarray(high), -np.asarray(low)])
    middle = turn @ (np.asarray(low) + high) / 2
    radius = np.linalg.norm(np.subtract(high, low)) / 2
    return (
        normals.astype(np.float32),
        offsets.astype(np.float32),
        middle.astype(np.float32),
        float(radius),
    )
