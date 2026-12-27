"""A reference walk that knows where everyone stands. Models never see this."""

from collections import deque
from math import hypot

import numpy as np

CELL = 0.2
MARGIN = 0.5  # keep this far from every centre, a little more than two bodies


def route(start, spots, friend, hall=None):
    """Floor points from start to within reach of the friend, or None if walled in."""
    from . import HALL, REACH

    hall = hall or HALL

    cols, rows = round(hall[0] / CELL), round((hall[1] - 1.5) / CELL)
    xs, ys = np.meshgrid((np.arange(cols) + 0.5) * CELL, (np.arange(rows) + 0.5) * CELL)
    free = np.ones((rows, cols), bool)
    goal = np.zeros((rows, cols), bool)
    for i, (x, y) in enumerate(spots):
        near = np.hypot(xs - x, ys - y)
        if i == friend:
            goal |= near < REACH - CELL
        free &= near > MARGIN
    free[:, 0] = free[:, -1] = free[0] = False
    first = (int(start[1] / CELL), int(start[0] / CELL))
    came = {first: None}
    queue = deque([first])
    while queue:
        at = queue.popleft()
        if goal[at]:
            path = []
            while at is not None:
                path.append(((at[1] + 0.5) * CELL, (at[0] + 0.5) * CELL))
                at = came[at]
            return path[::-1]
        for dr, dc in (
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ):
            to = (at[0] + dr, at[1] + dc)
            if not (0 <= to[0] < rows and 0 <= to[1] < cols) or to in came:
                continue
            if free[to] and free[at[0], to[1]] and free[to[0], at[1]]:
                came[to] = at
                queue.append(to)
    return None


def clear(a, b, spots):
    """True when the straight walk from a to b touches nobody."""
    from . import BODY

    steps = max(2, int(hypot(b[0] - a[0], b[1] - a[1]) / 0.05))
    line = np.linspace(a, b, steps)
    return (
        np.hypot(*(line[:, None] - spots[None]).transpose(2, 0, 1)).min()
        > 2 * BODY + 0.02
    )


def solve(env):
    """Walk the env to its friend; return the commands sent."""
    sent = []
    while env.reason == "searching":
        spots = env.people["spot"]
        path = route(env.spot, spots, env.friend, env.hall) or [
            tuple(spots[env.friend])
        ]
        others = np.delete(spots, env.friend, axis=0)
        aim = path[min(1, len(path) - 1)]
        for point in path[1:]:
            if hypot(point[0] - env.spot[0], point[1] - env.spot[1]) > 3 or not clear(
                env.spot, point, others
            ):
                break
            aim = point
        walk = min(3, hypot(aim[0] - env.spot[0], aim[1] - env.spot[1]))
        sent.append([round(float(env.bearing(aim)), 1), round(float(walk), 2)])
        env.step(sent[-1])
    return sent
