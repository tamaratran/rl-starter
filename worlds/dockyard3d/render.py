"""Perspective texture projection for headless Gym observations."""

from functools import cache
from math import ceil, cos, floor, radians, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from truckpark.physics import ENTRANCE, REAR
from worlds.fonts import sans

from .scene import CAMERAS, DESIGN_WIDTH, HEIGHT, NEAR, SURFACES, WIDTH

SCALE = WIDTH / DESIGN_WIDTH
LEFT_MIRROR, RIGHT_MIRROR = (
    tuple(round(v * SCALE) for v in cam.rect) for cam in CAMERAS[1:3]
)
WEB = Path(__file__).with_name("web")


@cache
def _texture(name, flip=False):
    with Image.open(WEB / f"{name}.webp") as src:
        image = src.convert("RGBA")
    if flip:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if name in ("cab", "rim"):
        return image.resize(
            tuple(round(n * SCALE) for n in image.size), Image.Resampling.LANCZOS
        )
    # Cache premultiplied pixels so Pillow doesn't convert the full texture per draw.
    return image.convert("RGBa")


def _rotation(yaw):
    c, s = cos(yaw), sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# Each surface maps homogeneous (u, v, 1) to a 3D point.
_PLANES = np.array(
    [(s.across, s.down, s.origin) for s in SURFACES], dtype=float
).transpose(0, 2, 1)
_FRAMES = np.array([s.frame for s in SURFACES])
_CORNERS = np.array([[0, 1, 1, 0], [0, 0, 1, 1], [1, 1, 1, 1]])


def _project(image, surface, matrix, corners, shade):
    x, y, z = corners
    if z.min() < NEAR:
        # Clip a quad straddling the eye before bounding its pixel footprint.
        poly = []
        for i in range(4):
            a, b = corners[:, i - 1], corners[:, i]
            if (a[2] < NEAR) != (b[2] < NEAR):
                poly.append(a + (b - a) * ((NEAR - a[2]) / (b[2] - a[2])))
            if b[2] >= NEAR:
                poly.append(b)
        x, y, z = np.array(poly).T
    x, y = x / z, y / z
    left, top = max(0, floor(x.min())), max(0, floor(y.min()))
    right, bottom = min(image.width, ceil(x.max())), min(image.height, ceil(y.max()))
    if left >= right or top >= bottom:
        return
    texture = _texture(surface.texture, surface.flip)
    # Pillow samples backwards, from the cropped destination to texture pixels.
    inverse = np.linalg.inv(matrix)
    inverse[:, 2] += left * inverse[:, 0] + top * inverse[:, 1]
    if abs(inverse[2, 2]) < 1e-10:
        return
    inverse[0] *= texture.width
    inverse[1] *= texture.height
    patch = texture.transform(
        (right - left, bottom - top),
        Image.Transform.PERSPECTIVE,
        (inverse / inverse[2, 2]).ravel()[:8],
        Image.Resampling.BILINEAR,
    ).convert("RGBA")
    if surface.frame == "trailer" and surface.texture in ("trailer", "front") and shade:
        patch = patch.point(
            [
                round(v * (1 - shade * k))
                for k in (0.43, 0.36, 0.28, 0)
                for v in range(256)
            ]
        )
    image.paste(patch, (left, top), patch)


def _view(pose, camera, planes):
    left, top, width, height = (round(n * SCALE) for n in camera.rect)
    view = Image.new("RGB", (width, height), "#83796a")
    eye = _rotation(pose.cab) @ camera.eye + (pose.x, pose.y, 0)
    relative = planes.copy()
    relative[_FRAMES != "sky", :, 2] -= eye
    f, h = camera.focal * SCALE, camera.horizon * SCALE
    projection = np.array([[width / 2, -f, 0], [h, 0, -f], [1, 0, 0]])
    matrices = projection @ _rotation(-pose.cab - camera.yaw) @ relative
    corners = matrices @ _CORNERS
    x, y, z = corners.transpose(1, 0, 2)
    visible = (
        (np.linalg.det(matrices) < -1e-8)
        & (z >= NEAR).any(axis=1)
        & (x >= 0).any(axis=1)
        & (x <= width * z).any(axis=1)
        & (y >= 0).any(axis=1)
        & (y <= height * z).any(axis=1)
    )
    shade = min(1, max(0, (pose.x + REAR * cos(pose.trailer) - ENTRANCE) / -REAR))
    for i in np.flatnonzero(visible):
        _project(view, SURFACES[i], matrices[i], corners[i], shade)
    if camera.mirror:
        view = view.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return view, (left, top)


def _dashboard(image, steer, speed, elapsed):
    rim = _texture("rim").rotate(steer * 4, Image.Resampling.BILINEAR)
    image.paste(rim, (round(368 * SCALE), round(625 * SCALE)), rim)
    draw = ImageDraw.Draw(image)
    for x, y, angle in (
        (589, 806, 270 - steer * 120 / 32),
        (770, 810, 150 + abs(speed) * 3.6 * 12),
    ):
        x, y = round(x * SCALE), round(y * SCALE)
        dx, dy = cos(radians(angle)), sin(radians(angle))
        draw.line((x, y, x + 23 * dx, y + 23 * dy), "#ff5933", 2)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), "#171619", "#433939")
    gear = "R" if speed < 0 else "D" if speed > 0 else "N"
    draw.text((408, 309), gear, "#ffb660", sans(17, True), anchor="mm")
    draw.text(
        (447, 309), f"{abs(speed):.1f} m/s", "#e3faff", sans(11, True), anchor="mm"
    )
    draw.text(
        (443, 328), f"{steer:+.0f}°   {elapsed:.1f} s", "#9dbbd1", sans(10), anchor="mm"
    )


def draw_cab_frame(pose, steer, speed, elapsed):
    planes = _PLANES.copy()
    for frame, yaw in (("cab", pose.cab), ("trailer", pose.trailer)):
        mask = _FRAMES == frame
        planes[mask] = _rotation(yaw) @ planes[mask]
        planes[mask, :, 2] += (pose.x, pose.y, 0)
    image = Image.new("RGB", (WIDTH, HEIGHT))
    for camera in CAMERAS:
        image.paste(*_view(pose, camera, planes))
    cab = _texture("cab")
    image.paste(cab, (0, 0), cab)
    _dashboard(image, steer, speed, elapsed)
    return image
