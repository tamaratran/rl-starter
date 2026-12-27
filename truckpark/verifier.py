"""Tracks the entire attempt at physics frequency. No model or image judge."""

from math import degrees, pi

from .physics import (
    CENTER,
    ENTRANCE,
    REAR,
    TARGET,
    TARGET_ZONE,
    WALLS,
    YARD,
    bodies,
    point,
    wrap,
)


class Verifier:
    def __init__(self, walls=WALLS, yard=YARD):
        self.walls, self.yard = walls, yard
        self.crossed_in_reverse = False
        self.stopped_for = 0.0
        self.reason = "driving"

    def update(self, prev, pose, speed, t):
        cab, trailer = bodies(pose)
        for name, obstacle in self.walls.items():
            if cab.intersects(obstacle) or trailer.intersects(obstacle):
                self.reason = "contact: " + name
                return
        if not self.yard.covers(cab) or not self.yard.covers(trailer):
            self.reason = "yard boundary"
            return
        if abs(degrees(wrap(pose.cab - pose.trailer))) >= 72:
            self.reason = "jackknife"
            return
        old_rear = point(prev, prev.trailer, REAR)[0]
        rear_x, rear_y = point(pose, pose.trailer, REAR)
        if old_rear < ENTRANCE <= rear_x:
            self.crossed_in_reverse = speed < 0 and 13.9 < rear_y < 18.1
        if rear_x < ENTRANCE:
            self.crossed_in_reverse = False
        docked = (
            self.crossed_in_reverse
            and TARGET_ZONE.covers(cab)
            and TARGET_ZONE.covers(trailer)
            and ((rear_x - TARGET) ** 2 + (rear_y - CENTER) ** 2 <= 0.5**2)
            and abs(degrees(wrap(pose.trailer - pi))) <= 5
            and abs(speed) < 0.05
        )
        self.stopped_for = self.stopped_for + t if docked else 0.0
        if self.stopped_for >= 1 - 1e-7:
            self.reason = "parked"
