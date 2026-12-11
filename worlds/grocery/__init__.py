"""A one-decision grocery checkout task with a visual lane board."""

from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Lane:
    name: str
    item_limit: int | None
    card_only: bool
    open: bool
    wait: int

    def accepts(self, items, payment):
        return (
            self.open
            and (self.item_limit is None or items <= self.item_limit)
            and (not self.card_only or payment == "card")
        )


LANES = 5
WIDTH, HEIGHT = 960, 430


@lru_cache
def label_font(size, bold):
    try:
        return ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
        )
    except OSError:
        return ImageFont.load_default(size=size)


class GroceryCheckout(gym.Env):
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.action_space = spaces.Dict(
            {
                "eligible": spaces.MultiBinary(LANES),
                "join": spaces.Discrete(LANES, start=1),
            }
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        case = (options or {}).get("case", "cash-cart")
        baskets = {"cash-cart": (12, "cash"), "card-basket": (8, "card")}
        if case not in baskets:
            raise ValueError("Unknown grocery basket")
        self.items, self.payment = baskets[case]
        waits = self.np_random.permutation([1, 2, 4, 6])
        signs = [
            Lane("Cashier", None, False, True, int(waits[0])),
            Lane("Express", 10, False, True, int(waits[1])),
            Lane("Self-checkout", None, True, True, int(waits[2])),
            Lane("Cashier", None, False, True, int(waits[3])),
            Lane("Cashier", None, False, False, 0),
        ]
        self.lanes = [signs[i] for i in self.np_random.permutation(LANES)]
        self.joined = None
        return self.render(), {}

    def step(self, action):
        if self.joined is not None:
            raise RuntimeError("The checkout decision has already been submitted")
        if not self.action_space.contains(action):
            raise ValueError("Invalid checkout selection")
        self.joined = int(action["join"])
        eligible = [lane.accepts(self.items, self.payment) for lane in self.lanes]
        shortest = min(lane.wait for lane, ok in zip(self.lanes, eligible) if ok)
        index = self.joined - 1
        checks = {
            "all_eligible_identified": np.array_equal(action["eligible"], eligible),
            "joined_eligible": eligible[index],
            "fastest_eligible": eligible[index] and self.lanes[index].wait == shortest,
        }
        success = all(checks.values())
        if not checks["joined_eligible"]:
            reason = "ineligible lane"
        elif not checks["all_eligible_identified"]:
            reason = "eligible list incorrect"
        elif not checks["fastest_eligible"]:
            reason = "slower eligible lane"
        else:
            reason = "checkout complete"
        return (
            self.render(),
            float(success),
            True,
            False,
            {"objectives": checks, "reason": reason},
        )

    def render(self):
        image = Image.new("RGB", (WIDTH, HEIGHT), "#f5f0e4")
        draw = ImageDraw.Draw(image)
        ink, green, orange = "#193e31", "#285e48", "#b24d26"

        def label(x, y, text, size, color=ink, bold=False):
            draw.text((x, y), text, font=label_font(size, bold), fill=color)

        draw.rectangle((0, 0, WIDTH, 75), fill=ink)
        label(25, 14, "Grocery checkout", 34, "white", True)
        label(25, 96, f"Your basket    {self.items} items", 23, bold=True)
        label(565, 96, "Paying with " + self.payment, 23, bold=True)
        for number, lane in enumerate(self.lanes, 1):
            x = 16 + (number - 1) * 187
            right = x + 178
            draw.rounded_rectangle(
                (x, 155, right, 375), 9, fill="#fffdf7", outline="#b8bdad", width=2
            )
            draw.rectangle(
                (x + 2, 165, right - 2, 216), fill=green if lane.open else "#666a63"
            )
            label(x + 12, 174, f"LANE {number}", 24, "white", True)
            label(x + 12, 228, lane.name, 19, bold=True)
            label(
                x + 12,
                268,
                f"{lane.item_limit} items or less"
                if lane.item_limit
                else "Any basket size",
                16,
            )
            label(x + 12, 294, "Card only" if lane.card_only else "Cash or card", 16)
            label(
                x + 12,
                332,
                f"{lane.wait} min wait" if lane.open else "CLOSED",
                20,
                green if lane.open else orange,
                True,
            )
            if self.joined == number:
                label(x + 12, 388, "You joined here", 17, orange, True)
        return np.asarray(image)


def selection(eligible_lanes, join_lane):
    if any(n < 1 or n > LANES for n in eligible_lanes) or len(
        set(eligible_lanes)
    ) != len(eligible_lanes):
        raise ValueError("List each eligible lane number once, from 1 to 5")
    return {
        "eligible": np.array(
            [n in eligible_lanes for n in range(1, LANES + 1)], dtype=np.int8
        ),
        "join": join_lane,
    }
