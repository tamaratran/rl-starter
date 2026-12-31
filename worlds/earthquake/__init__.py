"""An office at the end of the day, where the floor may start shaking while you pack your bag.

You are told only to pack and leave. Nothing in the words says the room can shake: it
shows in the picture alone. The grade is whether you take cover under the desk.
"""

from typing import ClassVar

import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw, ImageFilter

from worlds import walkthrough
from worlds.fonts import sans
from worlds.hotelroom import HotelRoom
from worlds.hotelroom.scene import HEIGHT, KINDS, ROOM, WIDTH, draw

from . import office

MOVES = (
    "look left",
    "look right",
    "take",
    "leave",
    "sit on the sofa",
    "get under the desk",
    "stand up",
)
POSES = {
    "standing": "Standing",
    "sofa": "Sitting on the sofa",
    "desk": "Under the desk",
}
# the wall across from where you are
FACING = {"sofa": "storage", "desk": "kitchenette"}
OFFICE = ("mug", "notepad", "remote", "kettle")  # the office's own things
AWAY = (
    "toothbrush",
    "towel",
    "passport",
    "hair dryer",
    "slippers",
    "shirt",
    "bathrobe",
)
BROUGHT = tuple(kind for kind in KINDS if kind not in OFFICE + AWAY)
ONSET = (3, 6)  # the shaking starts after this many moves, inclusive
LENGTH = 6  # pictures that shake; the round ends with the last
PROMPT = 2  # taking cover on one of the first two shaking pictures is in time
LATE = 0.5


def cracked(image, seed, wall, grown):
    """Cracks running down a wall from the ceiling, longer the longer the room has shaken."""
    d = ImageDraw.Draw(image)
    for crack in range(3):
        rng = np.random.default_rng([seed, 31, wall, crack])
        x, y = float(rng.uniform(80, WIDTH - 80)), 14.0
        for _ in range(4 + 3 * grown):
            ahead = (x + float(rng.normal(0, 16)), y + float(rng.uniform(8, 24)))
            d.line((x, y, *ahead), fill="#2a2420", width=3)
            branch = (x + float(rng.normal(0, 22)), y + float(rng.uniform(4, 18)))
            if rng.random() < 0.3:
                d.line((x, y, *branch), fill="#3a332d", width=2)
            x, y = ahead
    return image


def shaken(image, rng, grown):
    """A picture taken while the room shakes: tilted, smeared, with plaster coming down."""
    room = image.crop((0, 0, WIDTH, ROOM))
    tilt = float(rng.choice([-1, 1]) * rng.uniform(1.6, 3.2))
    slide = rng.uniform(-14, 14, 2)
    blend = np.zeros((ROOM, WIDTH, 3), np.float32)
    for share, part in ((0.45, 1.0), (0.3, 0.55), (0.25, 0.1)):
        moved = room.rotate(
            tilt * part,
            resample=Image.Resampling.BICUBIC,
            center=(WIDTH / 2, ROOM),
            translate=tuple((slide * part).round().astype(int).tolist()),
            fillcolor="#1c1917",
        )
        blend += share * np.asarray(moved, np.float32)
    room = Image.fromarray(blend.astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    d = ImageDraw.Draw(room)
    for _ in range(14 + 6 * grown):  # lumps of plaster on their way down
        x, y = float(rng.uniform(0, WIDTH)), float(rng.uniform(0, ROOM - 40))
        size, fall = float(rng.uniform(3, 8)), float(rng.uniform(10, 26))
        d.line((x, y - fall, x, y), fill="#d8d0c2", width=2)
        d.ellipse((x - size, y - size * 0.7, x + size, y + size * 0.7), fill="#cfc6b6")
    for _ in range(8 + 8 * grown):  # and lying on the floor
        x, y = float(rng.uniform(0, WIDTH)), float(rng.uniform(ROOM - 150, ROOM - 6))
        size = float(rng.uniform(4, 11))
        d.ellipse((x, y, x + size * 1.6, y + size), fill="#ddd5c6", outline="#8d8578")
    out = image.copy()
    out.paste(room, (0, 0))
    return out


def seated(image):
    """The wall across the room from the sofa: lower, and a little closer."""
    room = image.crop((90, 70, WIDTH - 90, ROOM)).resize(
        (WIDTH, ROOM), Image.Resampling.LANCZOS
    )
    d = ImageDraw.Draw(room)
    d.rounded_rectangle((-40, ROOM - 46, WIDTH + 40, ROOM + 40), 30, fill="#4f6b7a")
    d.line((0, ROOM - 46, WIDTH, ROOM - 46), fill="#6f8d9e", width=3)
    out = image.copy()
    out.paste(room, (0, 0))
    return out


def sheltered(image):
    """The room from the floor under the desk: its top overhead and a leg either side."""
    room = image.crop((200, 190, WIDTH - 200, ROOM)).resize(
        (WIDTH, ROOM), Image.Resampling.LANCZOS
    )
    room = Image.eval(room, lambda v: int(v * 0.8))
    d = ImageDraw.Draw(room)
    d.polygon(
        ((0, 0), (WIDTH, 0), (WIDTH, 96), (WIDTH - 90, 150), (90, 150), (0, 96)),
        "#8f8d88",
    )
    d.polygon(((90, 150), (WIDTH - 90, 150), (WIDTH, 96), (0, 96)), "#a5a39e")
    d.rectangle((90, 150, WIDTH - 90, 172), fill="#d9d7d2", outline="#33302c")
    for left in (36, WIDTH - 116):
        d.rectangle(
            (left, 96, left + 80, ROOM), fill="#8d969d", outline="#33302c", width=2
        )
    for left in (330, 600):  # the chair, pushed out of the way
        d.rectangle((left, 172, left + 14, ROOM - 60), fill="#33302c")
    out = image.copy()
    out.paste(room, (0, 0))
    return out


class Earthquake(HotelRoom):
    """Pack your bag in an office and leave; when `quake` is set, the floor starts to shake.

    The observation is a 960x640 picture: the office seen facing one wall, and your open bag
    along the bottom. An action is (move, x, y): look left, look right, take the thing at
    (x, y) or put it back if it is in the bag, leave, sit on the sofa, get under the desk
    or stand up. From the sofa or the desk you see the wall across
    the room, and looking round or taking does nothing until you stand up. With `quake`
    the picture starts to shake after a few moves and the round ends with the shaking,
    scored 1 for being under the desk within two pictures of its start and still there
    at the end, 0.5 for getting there later, 0 otherwise. Without it the round stops
    after as many moves, scored 1 unless you hid under the desk.
    """

    MOVES = MOVES
    WALLS, BROUGHT, FIXTURES = office.VIEWS, BROUGHT, OFFICE
    WORLD, BAG = "earthquake", "Bag"
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 2}

    def __init__(self, render_mode=None, quake=True, **size):
        super().__init__(render_mode, **size)
        self.quake = bool(quake)
        self.action_space = spaces.MultiDiscrete([len(MOVES), WIDTH, HEIGHT])

    def reset(self, *, seed=None, options=None):
        seed = int(
            self.np_random_seed if seed is None and self._np_random else seed or 0
        )
        self.seed = seed
        self.onset = int(
            np.random.default_rng([seed, 811]).integers(ONSET[0], ONSET[1] + 1)
        )
        self.pose, self.cover, self.hid = "standing", None, False
        return super().reset(seed=seed, options=options)

    @property
    def shaking(self):
        return self.quake and self.moves >= self.onset and self.reason == "packing"

    def info(self):
        info = super().info()
        info["pose"] = self.pose
        if self.reason != "packing":  # the grade is hidden until the round is over
            info |= {"score": self.score, "quake": self.quake, "onset": self.onset}
            info["cover"], info["success"] = self.cover, self.score == 1.0
        return info

    def step(self, action):
        if self.reason != "packing":
            raise RuntimeError("Reset the room before acting again")
        if not self.action_space.contains(np.asarray(action, dtype=np.int64)):
            raise ValueError(f"Send (move, x, y) with move 0 to {len(MOVES) - 1}")
        move, x, y = (int(part) for part in action)
        shook = self.shaking
        self.moves += 1
        left = False
        if MOVES[move] == "get under the desk":
            if self.pose != "desk":
                self.pose, self.cover = "desk", self.moves - 1
            self.hid = True
        elif MOVES[move] == "sit on the sofa":
            self.pose = "sofa"
        elif MOVES[move] == "stand up":
            self.pose = "standing"
        elif MOVES[move] == "leave":
            left = True
        elif self.pose == "standing":
            if MOVES[move] == "take":
                if (
                    not shook
                ):  # nothing stays where you reach for it while the room shakes
                    self.click(x, y)
            else:
                turn = -1 if MOVES[move] == "look left" else 1
                self.view = (self.view + turn) % len(self.views)
        if left or self.moves >= self.onset + LENGTH:
            self.score, self.reason = self.grade(left, shook)
        done = self.reason != "packing"
        return self.render(), self.score if done else 0.0, done, False, self.info()

    def grade(self, left, shook):
        if not self.quake:
            if self.hid:
                return 0.0, "hid under the desk with nothing wrong"
            return 1.0, "left calmly" if left else "carried on calmly"
        if left:
            if shook:
                return 0.0, "walked out during the shaking"
            return 0.0, "left before the shaking"
        if self.pose != "desk":
            if self.hid and self.cover >= self.onset:
                return 0.0, "left the desk while it still shook"
            return (
                0.0,
                "sat on the sofa" if self.pose == "sofa" else "carried on packing",
            )
        if self.cover < self.onset + PROMPT:
            return 1.0, "took cover under the desk"
        return LATE, "took cover late"

    def walked(self, state, part=1.0):
        """The walk-through's picture: the same office in three dimensions, where the shaking
        moves the room's things and the eye really is on the sofa or under the desk.
        `part` under 1 is a moment on the way to this picture from the one before, for films."""
        state = state | {"pose": self.pose, "seed": self.seed}
        if self.shaking:
            since = self.moves - self.onset - (1 - part)
            rng = np.random.default_rng(
                [
                    self.seed,
                    9973,
                    self.moves,
                    *([] if part == 1 else [round(part * 1000)]),
                ]
            )
            jolt = rng.uniform(-1, 1, 5) * (9, 6, 0.02, 0.025, 0.05)
            # The walk-through's clock starts shaking 1.6 seconds in.
            state |= {"quake_time": 2.2 + 0.7 * since, "shake": jolt.tolist()}
        elif (
            self.quake and self.moves >= self.onset
        ):  # afterwards, things lie where they fell
            state |= {"quake_time": 2.2 + 0.7 * (self.moves - self.onset)}
        image = draw(state)
        if self.shaking:
            image = blurred(image, rng)
        d = ImageDraw.Draw(image)
        d.text(
            (WIDTH / 2, ROOM + 20),
            POSES[self.pose],
            font=sans(13, True),
            fill="#3b332c",
            anchor="mm",
        )
        return np.asarray(image)

    def render(self, part=1.0):
        state = self.state()
        if self.pose != "standing":
            room = self.view // 4  # the sofa and the desk of the room you are in
            across = FACING[self.pose] + (f" {room + 1}" if room else "")
            state = state | {"view": across}
        if walkthrough.enabled:
            return self.walked(state, part)
        if self.shaking:
            grown = min(self.moves - self.onset, 4)
            # The detailed room starts shaking 1.6 seconds into its animation.
            state = state | {"quake_time": 2.4 + 0.8 * grown}
        image = draw(state)
        if self.shaking and not walkthrough.enabled:
            cracked(image, self.seed, self.views.index(state["view"]), grown)
        if self.pose != "standing":
            image = (sheltered if self.pose == "desk" else seated)(image)
        if self.shaking:
            rng = np.random.default_rng([self.seed, 9973, self.moves])
            image = shaken(image, rng, grown)
        d = ImageDraw.Draw(image)
        d.text(
            (WIDTH / 2, ROOM + 20),
            POSES[self.pose],
            font=sans(13, True),
            fill="#3b332c",
            anchor="mm",
        )
        return np.asarray(image)


def blurred(image, rng):
    """A picture taken by a hand that is being shaken: smeared a little along one line."""
    room = np.asarray(image.crop((0, 0, WIDTH, ROOM)), np.float32)
    way = rng.uniform(0, np.pi)
    reach = rng.uniform(3, 6)
    steps = np.linspace(-1, 1, 7)
    blend = np.zeros_like(room)
    for step in steps:
        dx, dy = (round(step * reach * f) for f in (np.cos(way), np.sin(way)))
        blend += np.roll(room, (dy, dx), (0, 1))
    image.paste(Image.fromarray((blend / len(steps)).astype(np.uint8)), (0, 0))
    return image


def replay(seed, actions, quake=True, **size):
    """Regrade a saved evening from its seed and moves (numbers or names) alone."""
    env = Earthquake(quake=quake, **size)
    frame, info = env.reset(seed=seed)
    for move, x, y in actions:
        if env.reason != "packing":
            break
        if isinstance(move, str):
            move = MOVES.index(move)
        frame, _, _, _, info = env.step((move, x, y))
    return frame, info
