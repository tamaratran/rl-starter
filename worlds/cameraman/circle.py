"""Six dancers in a circle around a camera on a tripod, which turns to film each in turn.

In the real video the dancers stand around the person filming, who turns from one to the next.
Here the camera stays on one spot in the middle of the office and only turns (`pan`), tips
(`tilt`) and zooms. A camera that never leaves its spot sees every point along one line of
sight at the same place in the picture, so a frame is graded from the directions of the lead
dancer's joints alone; she stands upright along them, where her
feet are on the carpet and she is as tall as a person.
"""

from functools import lru_cache

import numpy as np

from .moving import DIAGONAL, WORST, steady
from .scene import CUTS, FLOOR, HEIGHT, SHOTS, WIDTH, poses
from .tracked import background as moved_background
from .tracked import real_path

FOCAL = 285.0  # zoom 1 in picture pixels: a phone's main lens held upright
APART = 360 / SHOTS  # degrees between neighbours in the circle
LOW = [-60.0, -35.0, 0.5]
HIGH = [360.0, 35.0, 2.0]
EYE = np.array([0.0, 44.0, -110.0])  # the lens, in the page's coordinates: the middle of the room, 1.4 m up
TORSO = 66.0  # hips to shoulders, in the room's units (400 from carpet to ceiling)
SHOE = 1.1 / 5.3  # the soles are this much of a torso under the tracked ankles
LOST = 10.0  # a joint behind the lens counts as this far away, in frame diagonals


def axes(camera):
    """The lens's right, up and forward in the room (x right, y up, -z ahead at pan 0)."""
    pan, tilt = np.radians(camera[0]), np.radians(camera[1])
    ahead = np.array([np.sin(pan), 0.0, -np.cos(pan)])
    right = np.array([np.cos(pan), 0.0, np.sin(pan)])
    up = np.array([0.0, 1.0, 0.0])
    return right, np.cos(tilt) * up + np.sin(tilt) * ahead, np.cos(tilt) * ahead - np.sin(tilt) * up


def sight(points, camera):
    """Lines of sight from the lens through places in its picture (0 to 1 across and down)."""
    right, up, ahead = axes(camera)
    focal = camera[2] * FOCAL
    x, y = ((np.asarray(points) - 0.5) * (WIDTH, HEIGHT)).T
    return x[:, None] * right - y[:, None] * up + focal * ahead


def filmed(rays, camera):
    """Where lines of sight from the lens fall in the camera's picture."""
    right, up, ahead = axes(camera)
    rays = np.asarray(rays)
    depth = rays @ ahead
    scale = camera[2] * FOCAL / np.where(depth > 1e-6, depth, 1.0)
    flat = np.column_stack([rays @ right * scale / WIDTH, -(rays @ up) * scale / HEIGHT]) + 0.5
    flat[depth <= 1e-6] = LOST
    return flat


def upright(points, camera):
    """Lines of sight through flat joints, each reaching the upright plane the dancer stands in.

    The plane faces the tripod, one unit from it. Also how far off it has to be for her
    soles to touch the carpet, and the length of her torso in it.
    """
    rays = sight(points, camera)
    facing = rays[7:9].mean(axis=0) * (1, 0, 1)
    rays = rays / (rays @ (facing / np.linalg.norm(facing)))[:, None]
    torso = np.linalg.norm(rays[1:3].mean(axis=0) - rays[7:9].mean(axis=0))
    sole = min(rays[11][1], rays[12][1]) - SHOE * torso
    return rays, (EYE[1] + FLOOR) / -sole if sole < 0 else np.inf, torso


@lru_cache(maxsize=1)
def staged():
    """The real camera on every frame, and the lead dancer's joints in the room.

    Zoom is the measured one. The camera's turning and tipping within a cut follow the
    background's shift, about the direction of that dancer's place in the circle. The tip
    that shift cannot give is the one that makes the dancer a person's height once her feet
    are on the carpet.
    """
    cameras, joints = [], []
    for shot in range(SHOTS):
        cut = slice(CUTS[shot], CUTS[shot + 1])
        track, moved = poses()[cut], moved_background()[cut]
        zoom = real_path(shot)[0][:, 2]
        focal = zoom * FOCAL
        shift = steady(moved[:, :2])
        turned = -np.degrees(np.arctan(shift[:, 0] * WIDTH / focal))
        tipped = -np.degrees(np.arctan(shift[:, 1] * HEIGHT / focal))
        center = np.median(track[:, [1, 2, 7, 8], 0].mean(axis=1)) - 0.5
        aside = np.degrees(np.arctan(center * WIDTH / np.median(focal)))
        pan = shot * APART + turned - np.median(turned) - aside
        tipped -= np.median(tipped)

        low, high = -20.0, 40.0  # the nearer she stands the shorter she is and the lower the lens looks
        for _ in range(40):
            level = (low + high) / 2
            camera = np.column_stack([pan, level + tipped, zoom])
            fits = [upright(points, c)[1:] for points, c in zip(track, camera)]
            tall = np.median([away * torso for away, torso in fits]) > TORSO
            low, high = (level, high) if tall else (low, level)
        camera = np.column_stack([pan, level + tipped, zoom])
        away = np.array([upright(points, c)[1] for points, c in zip(track, camera)])
        reach = away
        away = steady(steady(np.minimum(away, 2 * np.median(away)), 9))
        away = np.minimum(away, reach)  # never so far off that her soles sink into the carpet
        cameras.append(camera)
        for points, c, far in zip(track, camera, away):
            joints.append(EYE + upright(points, c)[0] * far)
    return np.concatenate(cameras), np.array(joints)


def real_camera(shot=None):
    cameras = staged()[0]
    return cameras if shot is None else cameras[CUTS[shot] : CUTS[shot + 1]]


def differences(path):
    """How far each frame of a camera path is from the real video, in frame diagonals."""
    errors = []
    for frame, camera in enumerate(np.asarray(path, float)):
        seen = filmed(staged()[1][frame] - EYE, camera)
        gap = np.linalg.norm((seen - poses()[frame]) * DIAGONAL, axis=1)
        errors.append(float(min(gap.mean(), LOST)))
    return errors


def score(path):
    errors = differences(path)
    return float(np.clip(1 - np.asarray(errors) / WORST, 0, 1).mean()), errors
