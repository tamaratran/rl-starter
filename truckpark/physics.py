"""Low-speed, on-axle articulated vehicle in metres, radians and seconds."""

from dataclasses import dataclass
from math import atan2, cos, pi, radians, sin, tan

from shapely.geometry import Polygon, box

DT = 0.04
WHEELBASE = 3.65
TRAILER_AXLE = 8.75
REAR = -11.4  # Trailer rear relative to the tractor rear axle (the hitch).
CAB_NOSE = 4.65
MAX_SECONDS = 90
CENTER = 16
ENTRANCE = 38
TARGET = 56.0
YARD = box(0, 0, 58, 32)
TARGET_ZONE = box(38.4, 14.1, 56.75, 17.9)
WALLS = {
    "north doorpost": box(ENTRANCE, 18.1, 58, 32),
    "south doorpost": box(ENTRANCE, 0, 58, 13.9),
    "back wall": box(57.0, 13.9, 58, 18.1),
    "parked trailer": box(3, 3, 15, 5.55),
}
# The busy yard: the same bay at the end of a yard 30 m longer, with seven more parked
# trailers; two of them flank the lane into the bay.
BUSY_YARD = box(-30, 0, 58, 32)
BUSY_WALLS = WALLS | {
    f"parked trailer {n}": box(x, y, x + 12, y + 2.55)
    for n, (x, y) in enumerate(
        [
            (22, 9.2),
            (22, 20.25),
            (-28, 3),
            (-13, 3),
            (18, 3),
            (-28, 26.45),
            (-5, 26.45),
        ],
        2,
    )
}
BUSY_RUN = 5  # more two-second reverses between the approach and the bay


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    cab: float
    trailer: float


def wrap(a):
    return atan2(sin(a), cos(a))


def point(p, angle, longitudinal, lateral=0):
    return (
        p.x + longitudinal * cos(angle) - lateral * sin(angle),
        p.y + longitudinal * sin(angle) + lateral * cos(angle),
    )


def corners(p, angle, back, front, half_width):
    return [
        point(p, angle, u, w)
        for u, w in (
            (back, -half_width),
            (front, -half_width),
            (front, half_width),
            (back, half_width),
        )
    ]


def bodies(p):
    return (
        Polygon(corners(p, p.cab, -0.8, CAB_NOSE, 1.18)),
        Polygon(corners(p, p.trailer, REAR, 0.85, 1.25)),
    )


def approach(value, target, amount):
    return value + max(-amount, min(amount, target - value))


def integrate(p, distance, steer):
    """Midpoint integration by signed distance; reversing uses negative distance."""
    curvature = tan(radians(steer)) / WHEELBASE
    mid_cab = p.cab + distance * curvature / 2
    mid_trailer = p.trailer + distance * sin(p.cab - p.trailer) / (2 * TRAILER_AXLE)
    return Pose(
        p.x + distance * cos(mid_cab),
        p.y + distance * sin(mid_cab),
        wrap(p.cab + distance * curvature),
        wrap(p.trailer + distance * sin(mid_cab - mid_trailer) / TRAILER_AXLE),
    )


def steps(action, speed, steer):
    desired_steer, desired_speed, seconds = map(float, action)
    remaining = seconds
    while remaining > 1e-7:
        t = min(DT, remaining)
        v = approach(speed, desired_speed, 1.8 * t)
        a = approach(steer, desired_steer, 48 * t)
        yield t, (speed + v) * t / 2, (steer + a) / 2, v, a
        speed, steer, remaining = v, a, remaining - t


CASES = {
    "straight": "Straight approach",
    "angle": "Angled approach",
    "pullup": "Forward correction",
}


def reference(case, rng, run=0):
    variation = float(rng.uniform(0.82, 1.0))
    sign = int(rng.choice([-1, 1]))
    # Start poses are constructed by undoing a physically feasible maneuver below.
    approach_moves = {
        "straight": [],
        "angle": [[sign * 16, -1.7, 2], [sign * 12, -1.7, 1.8], [0, -1.7, 1.3]],
        "pullup": [
            [-sign * 10, 1.7, 2],
            [-sign * 10, 1.5, 1.4],
            [sign * 18, -1.7, 2],
            [sign * 18, -1.7, 2],
            [sign * 9, -1.7, 1.6],
            [0, -1.7, 1.6],
        ],
    }
    return (
        approach_moves[case]
        + [[0, -2, 1.9 * variation]]
        + [[0, -2, 2]] * (4 + run)
        + [[0, -1.0, 1.15], [0, 0, 2]]
    )


def starting_pose(actions):
    moves = []
    speed = steer = 0.0
    for action in actions:
        for _, distance, steering, new_speed, new_steer in steps(action, speed, steer):
            speed, steer = new_speed, new_steer
            moves.append((distance, steering))
    p = Pose(TARGET + REAR, CENTER, pi, pi)
    for d, a in reversed(moves):
        p = integrate(p, -d, a)
    return p
