"""First-person 3D cab-view and side-mirror renderer for Dockyard3D.

Uses the exact yard geometry and articulated vehicle dimensions from
``truckpark.physics`` so every visual cue in the windshield and mirrors matches
the deterministic parking verifier.
"""

from functools import lru_cache
from math import cos, radians, sin, tan

import numpy as np
from PIL import Image, ImageDraw

from truckpark.physics import CAB_NOSE, CENTER, ENTRANCE, REAR, TARGET, TRAILER_AXLE
from worlds.fonts import sans, typeface


def mono(size):
    return typeface("DejaVuSansMono.ttf", size)


WIDTH, HEIGHT = 640, 360

# Mirror viewport rectangles (x0, y0, width, height) inside the 640x360 frame.
LEFT_MIRROR = (12, 34, 138, 184)
LEFT_SPOTTER = (12, 224, 138, 72)
RIGHT_MIRROR = (490, 34, 138, 184)
RIGHT_SPOTTER = (490, 224, 138, 72)

NEAR = 0.25
SUN_DIR = np.array([-0.45, -0.35, 0.82], dtype=np.float32)
SUN_DIR /= np.linalg.norm(SUN_DIR)


def _rgb(hex_color):
    h = hex_color.lstrip("#")
    return np.array(
        [int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32
    )


def _shade(base_rgb, normal, ambient=0.62, diffuse=0.38):
    ndotl = max(0.0, float(np.dot(normal, SUN_DIR)))
    factor = ambient + diffuse * ndotl
    c = np.clip(base_rgb * factor, 0, 255).astype(np.uint8)
    return (int(c[0]), int(c[1]), int(c[2]))


def _box_quads(
    x0, y0, z0, x1, y1, z1, color, *, top_color=None, faces="all", outline=None
):
    """Return list of (4x3 quad, outward normal, rgb_tuple, outline) for an axis-aligned box."""
    base = _rgb(color)
    top_rgb = _rgb(top_color) if top_color else base
    all_faces = {
        "x-": (
            [[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]],
            (-1.0, 0.0, 0.0),
            base,
        ),
        "x+": (
            [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
            (1.0, 0.0, 0.0),
            base,
        ),
        "y-": (
            [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
            (0.0, -1.0, 0.0),
            base,
        ),
        "y+": (
            [[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]],
            (0.0, 1.0, 0.0),
            base,
        ),
        "z+": (
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
            (0.0, 0.0, 1.0),
            top_rgb,
        ),
    }
    wanted = all_faces.keys() if faces == "all" else faces
    out = []
    for k in wanted:
        pts, n, rgb = all_faces[k]
        out.append(
            (
                np.array(pts, dtype=np.float32),
                np.array(n, dtype=np.float32),
                _shade(rgb, n),
                outline,
            )
        )
    return out


def _flat_quad(x0, y0, x1, y1, z, color):
    pts = np.array(
        [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], dtype=np.float32
    )
    rgb = _rgb(color)
    return (
        pts,
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
        (int(rgb[0]), int(rgb[1]), int(rgb[2])),
        None,
    )


def _oriented_box(
    pose,
    angle,
    u0,
    u1,
    v0,
    v1,
    z0,
    z1,
    color,
    *,
    top_color=None,
    back_color=None,
    outline=None,
):
    """Build 3D faces for a vehicle-aligned box in local (u=forward, v=left, z=up) coords."""
    ca, sa = cos(angle), sin(angle)

    def wp(u, v, z):
        return [
            pose.x + u * ca - v * sa,
            pose.y + u * sa + v * ca,
            z,
        ]

    fwd = np.array([ca, sa, 0.0], dtype=np.float32)
    left = np.array([-sa, ca, 0.0], dtype=np.float32)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    base = _rgb(color)
    top_rgb = _rgb(top_color) if top_color else base
    back_rgb = _rgb(back_color) if back_color else base

    specs = [
        # Rear face (u0, normal = -fwd)
        (
            [wp(u0, v0, z0), wp(u0, v1, z0), wp(u0, v1, z1), wp(u0, v0, z1)],
            -fwd,
            back_rgb,
        ),
        # Front face (u1, normal = +fwd)
        ([wp(u1, v1, z0), wp(u1, v0, z0), wp(u1, v0, z1), wp(u1, v1, z1)], fwd, base),
        # Right face (v0, normal = -left)
        ([wp(u1, v0, z0), wp(u0, v0, z0), wp(u0, v0, z1), wp(u1, v0, z1)], -left, base),
        # Left face (v1, normal = +left)
        ([wp(u0, v1, z0), wp(u1, v1, z0), wp(u1, v1, z1), wp(u0, v1, z1)], left, base),
        # Top face (z1, normal = +up)
        ([wp(u0, v0, z1), wp(u1, v0, z1), wp(u1, v1, z1), wp(u0, v1, z1)], up, top_rgb),
    ]
    return [
        (np.array(pts, dtype=np.float32), n, _shade(rgb, n), outline)
        for pts, n, rgb in specs
    ]


@lru_cache(maxsize=1)
def _static_scene():
    """Precompute static ground markings and 3D yard/warehouse geometry."""
    ground_quads = []
    # Main concrete yard surface split into large tiles so near-plane clipping stays crisp.
    for x0 in range(0, 58, 12):
        x1 = min(58, x0 + 12)
        for y0 in range(0, 32, 8):
            y1 = min(32, y0 + 8)
            shade = "#cdd2ca" if ((x0 // 12 + y0 // 8) % 2 == 0) else "#c8cec6"
            ground_quads.append(_flat_quad(x0, y0, x1, y1, 0.0, shade))

    # Expansion seams on concrete.
    for x in range(6, 38, 6):
        ground_quads.append(_flat_quad(x - 0.05, 0.0, x + 0.05, 32.0, 0.005, "#b3bab2"))
    for y in range(6, 32, 6):
        ground_quads.append(_flat_quad(0.0, y - 0.05, 38.0, y + 0.05, 0.005, "#b3bab2"))

    # Yard white edge stripes.
    ground_quads.append(_flat_quad(0.2, 0.25, 37.8, 0.50, 0.01, "#eef0e6"))
    ground_quads.append(_flat_quad(0.2, 31.50, 37.8, 31.75, 0.01, "#eef0e6"))
    ground_quads.append(_flat_quad(0.25, 0.25, 0.50, 31.75, 0.01, "#eef0e6"))

    # Receiving bay green floor (x in [38, 57], y in [13.9, 18.1]).
    ground_quads.append(_flat_quad(ENTRANCE, 13.9, 57.0, 18.1, 0.012, "#9bc092"))
    # Green bay guide lines at y = 14.1 and y = 17.9.
    ground_quads.append(_flat_quad(38.4, 14.02, 56.75, 14.18, 0.018, "#3e7643"))
    ground_quads.append(_flat_quad(38.4, 17.82, 56.75, 17.98, 0.018, "#3e7643"))
    # Dashed white centerline leading into and along the bay (y = 16.0).
    for x in np.arange(28.0, 55.6, 1.4):
        ground_quads.append(
            _flat_quad(
                float(x), CENTER - 0.09, float(x + 0.72), CENTER + 0.09, 0.02, "#f4f5e2"
            )
        )
    # Rear stop line at x = 56.0 (bold bright green/white bar).
    ground_quads.append(
        _flat_quad(TARGET - 0.22, 14.1, TARGET + 0.22, 17.9, 0.022, "#2f6b36")
    )
    ground_quads.append(
        _flat_quad(TARGET - 0.08, 14.1, TARGET + 0.08, 17.9, 0.025, "#eef7e6")
    )

    solid_quads = []

    # Warehouse north wing (x: 38..58, y: 18.1..32, z: 0..6.2), segmented along x for clean depth sort.
    solid_quads.extend(
        _box_quads(
            ENTRANCE,
            18.1,
            0.0,
            58.0,
            32.0,
            6.2,
            "#8f9b93",
            top_color="#a1aba4",
            faces=("x-", "z+"),
            outline="#536159",
        )
    )
    # Warehouse south wing (x: 38..58, y: 0..13.9, z: 0..6.2).
    solid_quads.extend(
        _box_quads(
            ENTRANCE,
            0.0,
            0.0,
            58.0,
            13.9,
            6.2,
            "#8f9b93",
            top_color="#a1aba4",
            faces=("x-", "z+"),
            outline="#536159",
        )
    )
    # Segmented inner bay walls (4m panels) so wall decals & stop markers sort cleanly.
    for x0 in range(ENTRANCE, 58, 4):
        x1 = min(58, x0 + 4)
        solid_quads.extend(
            _box_quads(
                x0,
                18.1,
                0.0,
                x1,
                32.0,
                6.2,
                "#839088",
                faces=("y-",),
                outline="#5c6a62",
            )
        )
        solid_quads.extend(
            _box_quads(
                x0, 0.0, 0.0, x1, 13.9, 6.2, "#839088", faces=("y+",), outline="#5c6a62"
            )
        )
    # Warehouse header fascia above bay opening (z: 4.5..6.2).
    solid_quads.extend(
        _box_quads(
            ENTRANCE,
            13.9,
            4.5,
            58.0,
            18.1,
            6.2,
            "#627269",
            top_color="#89958d",
            faces=("x-", "z+"),
            outline="#3c4942",
        )
    )
    # High-contrast green header stripe above bay entrance ("BAY 01" fascia).
    solid_quads.extend(
        _box_quads(
            ENTRANCE - 0.05,
            14.4,
            4.85,
            ENTRANCE + 0.02,
            17.6,
            5.75,
            "#3f7a46",
            faces=("x-",),
            outline="#254d2a",
        )
    )
    # Back wall inside bay (x: 57..58, y: 13.9..18.1, z: 0..4.5).
    solid_quads.extend(
        _box_quads(
            57.0,
            13.9,
            0.0,
            58.0,
            18.1,
            4.5,
            "#596760",
            faces=("x-",),
            outline="#333e38",
        )
    )
    # Dock door + rubber dock bumpers on back wall.
    solid_quads.extend(
        _box_quads(
            56.92,
            14.6,
            1.1,
            57.0,
            17.4,
            4.1,
            "#7e8b84",
            faces=("x-",),
            outline="#45504a",
        )
    )
    for by in (14.45, 17.25):
        solid_quads.extend(
            _box_quads(
                56.85,
                by,
                0.85,
                57.0,
                by + 0.30,
                1.55,
                "#242c29",
                faces=("x-", "y-", "y+", "z+"),
            )
        )

    # Yellow/black hazard bollards & vertical stripes at both bay doorposts (x = 38).
    for y_wall, face_in in ((18.1, "y-"), (13.9, "y+")):
        y_off = -0.04 if y_wall > CENTER else 0.04
        for idx in range(5):
            z0 = idx * 0.48
            col = "#ebb93c" if idx % 2 == 0 else "#2a332f"
            # Facing west (front of doorpost)
            y_lo = y_wall if y_wall > CENTER else y_wall - 0.55
            y_hi = y_wall + 0.55 if y_wall > CENTER else y_wall
            solid_quads.extend(
                _box_quads(
                    ENTRANCE - 0.06,
                    y_lo,
                    z0,
                    ENTRANCE + 0.02,
                    y_hi,
                    z0 + 0.48,
                    col,
                    faces=("x-",),
                )
            )
            # Inner bay entrance stripe
            y_in0 = min(y_wall, y_wall + y_off)
            y_in1 = max(y_wall, y_wall + y_off)
            solid_quads.extend(
                _box_quads(
                    ENTRANCE,
                    y_in0,
                    z0,
                    ENTRANCE + 1.2,
                    y_in1,
                    z0 + 0.48,
                    col,
                    faces=(face_in,),
                )
            )

        # Vertical REAR STOP target stripe on inner bay walls at x = 56.0 so driver can gauge depth in mirrors!
        y_in0 = min(y_wall, y_wall + y_off * 2.0)
        y_in1 = max(y_wall, y_wall + y_off * 2.0)
        solid_quads.extend(
            _box_quads(
                TARGET - 0.28,
                y_in0,
                0.0,
                TARGET + 0.28,
                y_in1,
                4.1,
                "#2f853a",
                faces=(face_in,),
            )
        )
        solid_quads.extend(
            _box_quads(
                TARGET - 0.10,
                y_in0,
                0.0,
                TARGET + 0.10,
                y_in1,
                4.1,
                "#f2faea",
                faces=(face_in,),
            )
        )

    # Parked trailer obstacle (exact collision box x: 3..15, y: 3..5.55).
    solid_quads.extend(
        _box_quads(
            3.0,
            3.0,
            1.05,
            15.0,
            5.55,
            3.85,
            "#9ea8a3",
            top_color="#b8c0bc",
            faces="all",
            outline="#5a6560",
        )
    )
    # Parked trailer dark undercarriage / wheels.
    solid_quads.extend(
        _box_quads(
            4.0, 3.15, 0.0, 6.2, 5.4, 1.05, "#2f3835", faces=("x-", "x+", "y-", "y+")
        )
    )
    solid_quads.extend(
        _box_quads(
            12.8, 3.25, 0.0, 13.4, 5.3, 1.05, "#3d4743", faces=("x-", "x+", "y-", "y+")
        )
    )

    # Low concrete perimeter curbs & fence posts along west, south, and north yard boundaries.
    solid_quads.extend(
        _box_quads(-0.35, 0.0, 0.0, 0.0, 32.0, 0.75, "#78837c", faces=("x+", "z+"))
    )
    solid_quads.extend(
        _box_quads(0.0, -0.35, 0.0, 38.0, 0.0, 0.75, "#78837c", faces=("y+", "z+"))
    )
    solid_quads.extend(
        _box_quads(0.0, 32.0, 0.0, 38.0, 32.35, 0.75, "#78837c", faces=("y-", "z+"))
    )
    for y in range(2, 32, 6):
        solid_quads.extend(
            _box_quads(
                -0.25,
                y - 0.12,
                0.75,
                -0.05,
                y + 0.12,
                2.3,
                "#5a665f",
                faces=("x+", "y-", "y+"),
            )
        )
    for x in range(4, 38, 6):
        solid_quads.extend(
            _box_quads(
                x - 0.12,
                -0.25,
                0.75,
                x + 0.12,
                -0.05,
                2.3,
                "#5a665f",
                faces=("x-", "x+", "y+"),
            )
        )
        solid_quads.extend(
            _box_quads(
                x - 0.12,
                32.05,
                0.75,
                x + 0.12,
                32.25,
                2.3,
                "#5a665f",
                faces=("x-", "x+", "y-"),
            )
        )

    # Distant atmospheric industrial silhouettes outside the yard fence for heading cues.
    solid_quads.extend(
        _box_quads(
            -34.0, 2.0, 0.0, -24.0, 14.0, 6.5, "#a2b2bc", faces=("x+", "y-", "y+", "z+")
        )
    )
    solid_quads.extend(
        _box_quads(
            -32.0,
            17.0,
            0.0,
            -22.0,
            29.0,
            5.2,
            "#aebcc4",
            faces=("x+", "y-", "y+", "z+"),
        )
    )
    solid_quads.extend(
        _box_quads(
            -26.0, -14.0, 0.0, -12.0, -6.0, 5.5, "#a6b5be", faces=("x+", "y+", "z+")
        )
    )
    solid_quads.extend(
        _box_quads(
            -20.0, 38.0, 0.0, 6.0, 48.0, 6.8, "#a2b1ba", faces=("x+", "y-", "z+")
        )
    )

    return ground_quads, solid_quads


def _dynamic_vehicle(pose, *, include_hood=False, include_trailer=True):
    """Build 3D quads for the articulated trailer and tractor parts."""
    quads = []
    if include_trailer:
        # Main white insulated trailer box (u: REAR=-11.4 .. 0.85, v: -1.25 .. +1.25, z: 1.15 .. 3.95).
        quads.extend(
            _oriented_box(
                pose,
                pose.trailer,
                REAR,
                0.85,
                -1.25,
                1.25,
                1.15,
                3.95,
                "#e7ebe2",
                top_color="#f5f7f0",
                back_color="#cfd5cb",
                outline="#3c4d47",
            )
        )
        # Trailer dark undercarriage & tandem axle wheels around TRAILER_AXLE (-8.75).
        quads.extend(
            _oriented_box(
                pose,
                pose.trailer,
                -TRAILER_AXLE - 1.35,
                -TRAILER_AXLE + 1.35,
                -1.22,
                1.22,
                0.02,
                1.12,
                "#28322f",
                outline="#19201e",
            )
        )
        # Subtle panel ribs & amber rear side-marker strips on both sides of the trailer.
        ca, sa = cos(pose.trailer), sin(pose.trailer)
        left_n = np.array([-sa, ca, 0.0], dtype=np.float32)

        def twp(u, v, z):
            return [pose.x + u * ca - v * sa, pose.y + u * sa + v * ca, z]

        for side in (-1.0, 1.0):
            v = side * 1.265
            n = left_n if side > 0 else -left_n
            # Amber rear marker strip near trailer tail (very helpful visual anchor in mirrors!).
            pts = (
                [
                    twp(REAR + 0.05, v, 1.22),
                    twp(REAR + 1.45, v, 1.22),
                    twp(REAR + 1.45, v, 1.46),
                    twp(REAR + 0.05, v, 1.46),
                ]
                if side > 0
                else [
                    twp(REAR + 1.45, v, 1.22),
                    twp(REAR + 0.05, v, 1.22),
                    twp(REAR + 0.05, v, 1.46),
                    twp(REAR + 1.45, v, 1.46),
                ]
            )
            quads.append((np.array(pts, dtype=np.float32), n, (234, 160, 56), None))

            # Red rear corner marker lamp at top-rear of trailer.
            pts_top = (
                [
                    twp(REAR + 0.05, v, 3.68),
                    twp(REAR + 0.45, v, 3.68),
                    twp(REAR + 0.45, v, 3.88),
                    twp(REAR + 0.05, v, 3.88),
                ]
                if side > 0
                else [
                    twp(REAR + 0.45, v, 3.68),
                    twp(REAR + 0.05, v, 3.68),
                    twp(REAR + 0.05, v, 3.88),
                    twp(REAR + 0.45, v, 3.88),
                ]
            )
            quads.append((np.array(pts_top, dtype=np.float32), n, (214, 62, 52), None))

            # Subtle vertical ribs every 2.4m along the trailer flank for strong speed/depth cues.
            for u in (-9.2, -6.8, -4.4, -2.0):
                rpts = (
                    [
                        twp(u, v, 1.25),
                        twp(u + 0.14, v, 1.25),
                        twp(u + 0.14, v, 3.88),
                        twp(u, v, 3.88),
                    ]
                    if side > 0
                    else [
                        twp(u + 0.14, v, 1.25),
                        twp(u, v, 1.25),
                        twp(u, v, 3.88),
                        twp(u + 0.14, v, 3.88),
                    ]
                )
                quads.append(
                    (np.array(rpts, dtype=np.float32), n, (194, 201, 191), None)
                )

        # Rear tractor chassis / fifth-wheel deck visible in mirrors just ahead of trailer.
        quads.extend(
            _oriented_box(
                pose,
                pose.cab,
                -0.75,
                1.2,
                -0.92,
                0.92,
                0.35,
                1.05,
                "#33403c",
            )
        )
        # Rear tractor cab sleeper side cheeks visible at inner edge of mirrors.
        quads.extend(
            _oriented_box(
                pose,
                pose.cab,
                1.05,
                2.35,
                -1.16,
                1.16,
                1.05,
                2.95,
                "#e2752f",
                outline="#6e3c1b",
            )
        )

    if include_hood:
        # Orange tractor hood/bonnet visible through the front windshield.
        quads.extend(
            _oriented_box(
                pose,
                pose.cab,
                3.05,
                CAB_NOSE,
                -0.92,
                0.92,
                1.15,
                1.88,
                "#e97b34",
                top_color="#f3944c",
                outline="#6b3e1e",
            )
        )
        # Front fender shoulders on left & right of hood.
        for side in (-1.0, 1.0):
            v0, v1 = (0.88, 1.16) if side > 0 else (-1.16, -0.88)
            quads.extend(
                _oriented_box(
                    pose,
                    pose.cab,
                    3.25,
                    CAB_NOSE - 0.15,
                    v0,
                    v1,
                    1.05,
                    1.62,
                    "#d66a27",
                    top_color="#e97b34",
                    outline="#6b3e1e",
                )
            )

    return quads


def _clip_near(pts):
    """Clip a 3D polygon in camera space against z >= NEAR (Sutherland-Hodgman)."""
    out = []
    n = len(pts)
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        a_in = a[2] >= NEAR
        b_in = b[2] >= NEAR
        if a_in and b_in:
            out.append(b)
        elif a_in and not b_in:
            t = (NEAR - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
        elif not a_in and b_in:
            t = (NEAR - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
            out.append(b)
    return out


def _camera_basis(yaw, pitch):
    """Return (forward, right, up) unit vectors in world coordinates."""
    cy, sy = cos(yaw), sin(yaw)
    cp, sp = cos(pitch), sin(pitch)
    fwd = np.array([cy * cp, sy * cp, sp], dtype=np.float32)
    right = np.array([sy, -cy, 0.0], dtype=np.float32)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)
    return fwd, right, up


@lru_cache(maxsize=8)
def _sky_ground_backdrop(w, h, horizon_y):
    """Precompute a crisp daylight sky + horizon backdrop."""
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    hy = max(0, min(h, round(horizon_y)))
    if hy > 0:
        t = np.linspace(0.0, 1.0, hy, dtype=np.float32)[:, None]
        sky_top = np.array([118, 166, 212], dtype=np.float32)
        sky_bot = np.array([212, 228, 238], dtype=np.float32)
        arr[:hy] = (sky_top * (1.0 - t) + sky_bot * t).astype(np.uint8)[:, None, :]
    if hy < h:
        t = np.linspace(0.0, 1.0, h - hy, dtype=np.float32)[:, None]
        g_top = np.array([175, 184, 174], dtype=np.float32)
        g_bot = np.array([150, 158, 150], dtype=np.float32)
        arr[hy:] = (g_top * (1.0 - t) + g_bot * t).astype(np.uint8)[:, None, :]
    return Image.fromarray(arr)


def _render_view(
    eye,
    yaw,
    pitch,
    fov_x_deg,
    size,
    ground_quads,
    solid_quads,
    *,
    mirror_x=False,
):
    """Render a 3D perspective view into a PIL Image."""
    w, h = size
    fwd, right, up = _camera_basis(yaw, pitch)
    rot = np.stack([right, up, fwd], axis=0)  # (3, 3): world -> cam (cx, cy, cz)
    focal = (w * 0.5) / tan(radians(fov_x_deg * 0.5))
    cx0, cy0 = w * 0.5, h * 0.5

    # Horizon line: project a point infinitely far along horizontal forward.
    horiz_dir = np.array([cos(yaw), sin(yaw), 0.0], dtype=np.float32)
    hcam = rot @ horiz_dir
    horizon_y = cy0 - focal * (hcam[1] / max(hcam[2], 1e-4))
    img = _sky_ground_backdrop(w, h, round(horizon_y)).copy()
    draw = ImageDraw.Draw(img)

    def draw_group(quads, *, sort_depth=True, cull_backface=False):
        if not quads:
            return
        pts_all = np.stack([q[0] for q in quads], axis=0)  # (N, 4, 3)
        rel = pts_all - eye[None, None, :]
        cam = np.einsum("ij,nkj->nki", rot, rel)  # (N, 4, 3)
        z_max = cam[:, :, 2].max(axis=1)
        valid = z_max > NEAR

        if cull_backface:
            normals = np.stack([q[1] for q in quads], axis=0)
            centers = pts_all.mean(axis=1)
            to_eye = eye[None, :] - centers
            facing = np.einsum("ni,ni->n", normals, to_eye) > 0.0
            valid &= facing

        indices = np.flatnonzero(valid)
        if len(indices) == 0:
            return

        if sort_depth:
            # Sort far-to-near using Euclidean distance to quad center for clean painter's order.
            centers = pts_all[indices].mean(axis=1)
            dist2 = np.sum((centers - eye[None, :]) ** 2, axis=1)
            order = indices[np.argsort(-dist2)]
        else:
            order = indices

        for idx in order:
            cpts = cam[idx]
            if cpts[:, 2].min() < NEAR:
                clipped = _clip_near(cpts)
                if len(clipped) < 3:
                    continue
                cpts = np.asarray(clipped, dtype=np.float32)
            inv_z = focal / cpts[:, 2]
            sx = cx0 + cpts[:, 0] * inv_z
            sy = cy0 - cpts[:, 1] * inv_z
            if mirror_x:
                sx = w - sx
            if sx.max() < 0 or sx.min() > w or sy.max() < 0 or sy.min() > h:
                continue
            poly = list(zip(sx.tolist(), sy.tolist()))
            _, _, fill, outline = quads[idx]
            draw.polygon(poly, fill=fill, outline=outline)

    # 1. Ground slab & markings in painter's order (base concrete -> seams -> bay floor -> lines).
    draw_group(ground_quads, sort_depth=False, cull_backface=False)
    # 2. 3D buildings, parked trailer, and articulated tractor-trailer sorted far-to-near.
    draw_group(solid_quads, sort_depth=True, cull_backface=True)
    return img


def _draw_cab_interior(img, steer, speed, elapsed):
    """Overlay the tractor cab frame, dashboard, steering wheel, and gauges."""
    d = ImageDraw.Draw(img)

    # Roof headliner & sun visor.
    d.polygon(
        [(0, 0), (WIDTH, 0), (WIDTH, 32), (WIDTH - 20, 26), (20, 26), (0, 32)],
        fill="#1c2226",
    )
    d.line([(0, 32), (20, 26), (WIDTH - 20, 26), (WIDTH, 32)], fill="#343f46", width=2)

    # Left & right A-pillars framing the windshield.
    d.polygon([(0, 0), (165, 0), (154, 28), (144, 285), (0, 285)], fill="#181e22")
    d.polygon(
        [
            (WIDTH, 0),
            (WIDTH - 165, 0),
            (WIDTH - 154, 28),
            (WIDTH - 144, 285),
            (WIDTH, 285),
        ],
        fill="#181e22",
    )
    # Subtle window rubber seal inside A-pillars.
    d.line([(154, 26), (144, 285)], fill="#39444c", width=3)
    d.line([(WIDTH - 154, 26), (WIDTH - 144, 285)], fill="#39444c", width=3)

    # Dashboard base across bottom of frame.
    d.polygon(
        [
            (0, 282),
            (144, 276),
            (WIDTH - 144, 276),
            (WIDTH, 282),
            (WIDTH, HEIGHT),
            (0, HEIGHT),
        ],
        fill="#1e2429",
    )
    d.line(
        [(0, 282), (144, 276), (WIDTH - 144, 276), (WIDTH, 282)],
        fill="#3d4952",
        width=2,
    )

    # Instrument binnacle (to the right of the steering wheel so nothing overlaps).
    d.rounded_rectangle(
        [(278, 286), (478, 352)], radius=10, fill="#11161a", outline="#344049", width=2
    )
    gear = "R" if speed < -0.05 else "D" if speed > 0.05 else "N"
    gear_col = "#f3a748" if gear == "R" else "#7de09b" if gear == "D" else "#c9d4dc"
    d.text((298, 319), gear, font=sans(24, bold=True), fill=gear_col, anchor="mm")
    d.line([(318, 294), (318, 344)], fill="#273139", width=1)
    d.text((366, 305), f"{speed:+.1f} m/s", font=mono(12), fill="#dde6ec", anchor="mm")
    d.text(
        (366, 331),
        f"STEER {steer:+.0f}\u00b0",
        font=mono(11),
        fill="#a8b7c2",
        anchor="mm",
    )
    d.line([(416, 294), (416, 344)], fill="#273139", width=1)
    d.text((447, 305), "TIME", font=sans(9, bold=True), fill="#7b8d99", anchor="mm")
    d.text((447, 329), f"{elapsed:4.1f}s", font=mono(13), fill="#dde6ec", anchor="mm")

    # Steering wheel on driver side (left, rotating cleanly with steer angle).
    wx, wy, wr = 208, 366, 62
    d.ellipse([(wx - wr, wy - wr), (wx + wr, wy + wr)], outline="#2c353d", width=10)
    d.ellipse(
        [(wx - wr + 3, wy - wr + 3), (wx + wr - 3, wy + wr - 3)],
        outline="#14191d",
        width=2,
    )
    # 3 spokes rotated proportionally to steering angle (-32..+32 deg -> -160..+160 deg wheel rotation).
    wheel_rad = radians(steer * 5.0)
    for base_ang in (0.0, radians(180), radians(270)):
        ang = base_ang - wheel_rad
        ex = wx + (wr - 7) * cos(ang)
        ey = wy + (wr - 7) * sin(ang)
        d.line([(wx, wy), (ex, ey)], fill="#2b343c", width=7)
    d.ellipse(
        [(wx - 14, wy - 14), (wx + 14, wy + 14)],
        fill="#1c2329",
        outline="#4a5863",
        width=2,
    )


def _paste_mirror(base_img, mirror_img, rect, label, *, convex=False):
    """Mount a rendered mirror image inside a realistic bezel and bracket."""
    x0, y0, w, h = rect
    d = ImageDraw.Draw(base_img)
    # Horizontal mounting arm connecting bezel to A-pillar.
    arm_y = y0 + h // 2
    if x0 < WIDTH // 2:
        d.line([(x0 + w, arm_y), (x0 + w + 16, arm_y)], fill="#4a555e", width=5)
    else:
        d.line([(x0 - 16, arm_y), (x0, arm_y)], fill="#4a555e", width=5)

    pad = 4
    d.rounded_rectangle(
        [(x0 - pad, y0 - pad), (x0 + w + pad, y0 + h + pad)],
        radius=8 if convex else 6,
        fill="#273038",
        outline="#687682" if not convex else "#52606b",
        width=2,
    )
    base_img.paste(mirror_img, (x0, y0))
    # Subtle glass rim and label pill.
    d.rectangle([(x0, y0), (x0 + w - 1, y0 + h - 1)], outline="#94a3ae", width=1)
    if label:
        d.rectangle([(x0 + 4, y0 + 4), (x0 + 70, y0 + 18)], fill="#141a1e")
        d.text(
            (x0 + 37, y0 + 11),
            label,
            font=sans(9, bold=True),
            fill="#d7e2e8",
            anchor="mm",
        )


def draw_cab_frame(pose, steer, speed=0.0, elapsed=0.0):
    """Render the complete 640x360 first-person cab + side-mirror observation."""
    ground_quads, static_solids = _static_scene()

    ca, sa = cos(pose.cab), sin(pose.cab)

    def cab_pt(u, v, z):
        return np.array(
            [pose.x + u * ca - v * sa, pose.y + u * sa + v * ca, z], dtype=np.float32
        )

    # 1. Forward driver's-seat windshield camera.
    fwd_solids = static_solids + _dynamic_vehicle(
        pose, include_hood=True, include_trailer=False
    )
    driver_eye = cab_pt(2.35, 0.52, 2.58)
    frame = _render_view(
        driver_eye,
        pose.cab,
        radians(-7.5),
        74.0,
        (WIDTH, HEIGHT),
        ground_quads,
        fwd_solids,
        mirror_x=False,
    )

    # 2. Cab interior frame, dashboard, and steering wheel.
    _draw_cab_interior(frame, steer, speed, elapsed)

    # 3. Rear-facing mirrored views for both West-Coast mirrors and convex blind-spot mirrors.
    rear_solids = static_solids + _dynamic_vehicle(
        pose, include_hood=False, include_trailer=True
    )
    rear_yaw = pose.cab + np.pi

    left_eye = cab_pt(2.85, 1.46, 2.52)
    left_main = _render_view(
        left_eye,
        rear_yaw - radians(4.5),
        radians(-6.0),
        38.0,
        (LEFT_MIRROR[2], LEFT_MIRROR[3]),
        ground_quads,
        rear_solids,
        mirror_x=True,
    )
    left_spot = _render_view(
        cab_pt(2.85, 1.48, 2.15),
        rear_yaw - radians(15.0),
        radians(-11.0),
        76.0,
        (LEFT_SPOTTER[2], LEFT_SPOTTER[3]),
        ground_quads,
        rear_solids,
        mirror_x=True,
    )

    right_eye = cab_pt(2.85, -1.46, 2.52)
    right_main = _render_view(
        right_eye,
        rear_yaw + radians(4.5),
        radians(-6.0),
        38.0,
        (RIGHT_MIRROR[2], RIGHT_MIRROR[3]),
        ground_quads,
        rear_solids,
        mirror_x=True,
    )
    right_spot = _render_view(
        cab_pt(2.85, -1.48, 2.15),
        rear_yaw + radians(15.0),
        radians(-11.0),
        76.0,
        (RIGHT_SPOTTER[2], RIGHT_SPOTTER[3]),
        ground_quads,
        rear_solids,
        mirror_x=True,
    )

    _paste_mirror(frame, left_main, LEFT_MIRROR, "L MIRROR")
    _paste_mirror(frame, left_spot, LEFT_SPOTTER, "WIDE L", convex=True)
    _paste_mirror(frame, right_main, RIGHT_MIRROR, "R MIRROR")
    _paste_mirror(frame, right_spot, RIGHT_SPOTTER, "WIDE R", convex=True)

    return frame
