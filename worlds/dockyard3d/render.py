"""Perspective texture projection for headless Gym observations."""

from functools import cache
from math import ceil, cos, floor, radians, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from truckpark.physics import ENTRANCE, REAR
from worlds import walkthrough
from worlds.fonts import sans

from .scene import CAMERAS, DESIGN_WIDTH, HEIGHT, NEAR, SURFACES, WIDTH

SCALE = WIDTH / DESIGN_WIDTH
LEFT_MIRROR, RIGHT_MIRROR = (
    tuple(round(v * SCALE) for v in cam.rect) for cam in CAMERAS[1:3]
)
WEB = Path(__file__).with_name("web")


@cache
def _texture(name, flip=False):
    if (
        name == "paving"
    ):  # the bare stretch of the yard picture, under no line or shadow
        with Image.open(WEB / "ground.webp") as src:
            image = src.convert("RGBA").crop((40, 1130, 520, 1500))
    else:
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
@cache
def _laid(surfaces):
    """The planes of a scene and the frame each one moves with."""
    planes = np.array(
        [(s.across, s.down, s.origin) for s in surfaces], dtype=float
    ).transpose(0, 2, 1)
    return planes, np.array([s.frame for s in surfaces])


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


@cache
def _from_yard(surfaces):
    """The drawing order with the parked trailers after the rest of the yard."""
    parked = [
        i
        for i, s in enumerate(surfaces)
        if s.frame == "yard" and s.texture in ("side", "doors", "front")
    ]
    rest = [i for i in range(len(surfaces)) if i not in parked]
    moving = next(
        n for n, i in enumerate(rest) if surfaces[i].frame in ("trailer", "cab")
    )
    return rest[:moving] + parked + rest[moving:]


def _view(pose, camera, planes, surfaces):
    frames = _laid(surfaces)[1]
    left, top, width, height = (round(n * SCALE) for n in camera.rect)
    view = Image.new("RGB", (width, height), "#83796a")
    eye = _rotation(pose.cab) @ camera.eye + (pose.x, pose.y, 0)
    if walkthrough.enabled and surfaces is SURFACES:
        yaw = pose.cab + camera.yaw
        view = walkthrough.render(
            "dockyard3d", width=width, height=height,
            position=[20 * eye[0], 20 * eye[2], -20 * eye[1]],
            rotation=[0, yaw - radians(90), 0], near=NEAR * 20,
            focal=camera.focal * SCALE, middle=[width / 2, camera.horizon * SCALE],
            state=[pose.x, pose.y, pose.cab, pose.trailer, int(camera.mirror)],
        )
        if camera.mirror:
            view = view.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return view, (left, top)
    relative = planes.copy()
    relative[frames != "sky", :, 2] -= eye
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
    # Later surfaces cover earlier ones. Seen from the yard the parked trailers stand in
    # front of the warehouse and its bay; seen from inside the bay they are behind them.
    order = _from_yard(surfaces) if eye[0] < ENTRANCE else range(len(surfaces))
    for i in order:
        if visible[i]:
            _project(view, surfaces[i], matrices[i], corners[i], shade)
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


def draw_controls_overlay(image, *, gear="R", steer_deg=0.0, gas=0.0, brake=0.0):
    """Overlay high-contrast controller buttons (steer left/right, gear, brake, gas) on the cab."""
    w, h = image.size
    sx, sy = w / WIDTH, h / HEIGHT

    def rx(val):
        return round(val * sx)

    def ry(val):
        return round(val * sy)

    def fsize(pt):
        return max(8, round(pt * sy))

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    y0, y1 = ry(286), ry(348)
    rad = max(6, round(10 * sy))
    bw_on = max(1, round(2 * sy))
    bw_off = max(1, round(1 * sy))
    f_main = sans(fsize(12), True)
    f_sub = sans(fsize(11), True)
    f_gear = sans(fsize(16), True)
    f_gear_sub = sans(fsize(9), True)

    left_on = steer_deg >= 1.0
    right_on = steer_deg <= -1.0
    brake_on = brake > 0.05
    gas_on = gas > 0.05

    # Bottom-left: STEER LEFT / RIGHT buttons
    d.rounded_rectangle(
        (rx(12), y0, rx(122), y1),
        radius=rad,
        fill=(37, 99, 235, 240) if left_on else (18, 20, 26, 238),
        outline=(255, 255, 255, 240) if left_on else (255, 255, 255, 95),
        width=bw_on if left_on else bw_off,
    )
    d.text(
        (rx(67), ry(307 if left_on else 317)),
        "<- LEFT",
        fill=(255, 255, 255, 255) if left_on else (175, 183, 196, 255),
        font=f_main,
        anchor="mm",
    )
    if left_on:
        d.text(
            (rx(67), ry(330)),
            f"{abs(steer_deg):.0f}°",
            fill=(219, 234, 254, 255),
            font=f_sub,
            anchor="mm",
        )

    d.rounded_rectangle(
        (rx(130), y0, rx(240), y1),
        radius=rad,
        fill=(37, 99, 235, 240) if right_on else (18, 20, 26, 238),
        outline=(255, 255, 255, 240) if right_on else (255, 255, 255, 95),
        width=bw_on if right_on else bw_off,
    )
    d.text(
        (rx(185), ry(307 if right_on else 317)),
        "RIGHT ->",
        fill=(255, 255, 255, 255) if right_on else (175, 183, 196, 255),
        font=f_main,
        anchor="mm",
    )
    if right_on:
        d.text(
            (rx(185), ry(330)),
            f"{abs(steer_deg):.0f}°",
            fill=(219, 234, 254, 255),
            font=f_sub,
            anchor="mm",
        )

    # Bottom-right: GEAR + BRAKE + GAS buttons
    is_rev = gear == "R"
    gear_fill = (255, 176, 32, 245) if is_rev else (74, 222, 128, 245)
    d.rounded_rectangle(
        (rx(386), y0, rx(444), y1),
        radius=rad,
        fill=gear_fill,
        outline=(255, 255, 255, 220),
        width=bw_on,
    )
    d.text((rx(415), ry(308)), gear, fill=(17, 17, 17, 255), font=f_gear, anchor="mm")
    d.text(
        (rx(415), ry(332)),
        "REV" if is_rev else "DRIVE",
        fill=(17, 17, 17, 255),
        font=f_gear_sub,
        anchor="mm",
    )

    d.rounded_rectangle(
        (rx(452), y0, rx(536), y1),
        radius=rad,
        fill=(239, 68, 68, 245) if brake_on else (18, 20, 26, 238),
        outline=(255, 255, 255, 240) if brake_on else (255, 255, 255, 95),
        width=bw_on if brake_on else bw_off,
    )
    d.text(
        (rx(494), ry(307)),
        "BRAKE",
        fill=(255, 255, 255, 255) if brake_on else (175, 183, 196, 255),
        font=f_main,
        anchor="mm",
    )
    d.text(
        (rx(494), ry(330)),
        f"{round(brake * 100)}%",
        fill=(255, 255, 255, 255) if brake_on else (138, 146, 160, 255),
        font=f_sub,
        anchor="mm",
    )

    d.rounded_rectangle(
        (rx(544), y0, rx(628), y1),
        radius=rad,
        fill=(34, 197, 94, 245) if gas_on else (18, 20, 26, 238),
        outline=(255, 255, 255, 240) if gas_on else (255, 255, 255, 95),
        width=bw_on if gas_on else bw_off,
    )
    d.text(
        (rx(586), ry(307)),
        "GAS",
        fill=(255, 255, 255, 255) if gas_on else (175, 183, 196, 255),
        font=f_main,
        anchor="mm",
    )
    d.text(
        (rx(586), ry(330)),
        f"{round(gas * 100)}%",
        fill=(255, 255, 255, 255) if gas_on else (138, 146, 160, 255),
        font=f_sub,
        anchor="mm",
    )

    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def draw_cab_frame(
    pose,
    steer,
    speed,
    elapsed,
    *,
    gear=None,
    gas=None,
    brake=None,
    cmd_steer=None,
    show_controls=True,
    surfaces=None,
):
    surfaces = surfaces or SURFACES
    planes, frames = _laid(surfaces)
    planes = planes.copy()
    for frame, yaw in (("cab", pose.cab), ("trailer", pose.trailer)):
        mask = frames == frame
        planes[mask] = _rotation(yaw) @ planes[mask]
        planes[mask, :, 2] += (pose.x, pose.y, 0)
    image = Image.new("RGB", (WIDTH, HEIGHT))
    for camera in CAMERAS:
        image.paste(*_view(pose, camera, planes, surfaces))
    cab = _texture("cab")
    image.paste(cab, (0, 0), cab)
    _dashboard(image, steer, speed, elapsed)
    if show_controls:
        active_gear = gear if gear in ("R", "D") else ("D" if speed > 0.05 else "R")
        active_gas = float(gas) if gas is not None else min(1.0, abs(speed) / 2.0)
        active_brake = float(brake) if brake is not None else 0.0
        active_steer = float(steer if cmd_steer is None else cmd_steer)
        image = draw_controls_overlay(
            image,
            gear=active_gear,
            steer_deg=active_steer,
            gas=active_gas,
            brake=active_brake,
        )
    return image
