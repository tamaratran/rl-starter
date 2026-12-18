"""A realistic visual grocery checkout task with live shopper queues and no posted wait times."""

from dataclasses import dataclass
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from worlds.fonts import sans as label_font


@dataclass(frozen=True)
class Shopper:
    items: int
    shirt: tuple[int, int, int] = (72, 114, 168)
    hair: tuple[int, int, int] = (54, 42, 34)

    @property
    def uses_cart(self) -> bool:
        return self.items > 8


@dataclass(frozen=True)
class Lane:
    name: str
    item_limit: int | None
    card_only: bool
    open: bool
    wait: int = 0
    queue: tuple[Shopper, ...] = ()
    has_bagger: bool = False
    assist_light: bool = False

    def __post_init__(self):
        if self.open and self.wait == 0 and self.queue:
            object.__setattr__(self, "wait", self.compute_wait_seconds())

    def compute_wait_seconds(self) -> int:
        if not self.open:
            return 0
        self_checkout = self.name == "Self-checkout"
        sec_per_item = 7 if self_checkout else (3 if self.has_bagger else 5)
        overhead = 50 if self_checkout else 30
        total = sum(overhead + shopper.items * sec_per_item for shopper in self.queue)
        if self.assist_light:
            total += 90
        return int(total)

    def accepts(self, items, payment):
        return (
            self.open
            and (self.item_limit is None or items <= self.item_limit)
            and (not self.card_only or payment == "card")
        )


LANES = 5
WIDTH, HEIGHT = 960, 430

SHIRT_PALETTE = (
    (66, 112, 166),
    (176, 78, 72),
    (194, 134, 58),
    (96, 86, 148),
    (64, 138, 124),
    (152, 86, 124),
    (116, 128, 72),
    (84, 96, 114),
)
HAIR_PALETTE = (
    (44, 34, 28),
    (88, 60, 38),
    (148, 108, 62),
    (168, 164, 156),
    (118, 56, 38),
)
GROCERY_COLORS = (
    (82, 154, 72),  # produce
    (224, 174, 58),  # cereal box
    (238, 240, 244),  # milk carton
    (196, 76, 66),  # canned goods / apples
    (198, 142, 84),  # bakery bread
    (86, 142, 198),  # water / detergent
    (156, 98, 168),  # snack bag
)


def _format_duration(seconds: int) -> str:
    mins, secs = divmod(seconds, 60)
    return f"{mins}m {secs:02d}s" if mins else f"{secs}s"


def _make_shopper(rng, items: int) -> Shopper:
    shirt = SHIRT_PALETTE[int(rng.integers(len(SHIRT_PALETTE)))]
    hair = HAIR_PALETTE[int(rng.integers(len(HAIR_PALETTE)))]
    return Shopper(items=int(items), shirt=shirt, hair=hair)


def _sample_queue(
    rng, *, item_limit: int | None, self_checkout: bool
) -> tuple[Shopper, ...]:
    n_shoppers = int(rng.integers(1, 5))
    shoppers = []
    for _ in range(n_shoppers):
        if item_limit is not None:
            items = int(rng.integers(2, item_limit + 1))
        elif self_checkout:
            items = int(rng.integers(3, 18))
        else:
            # Mix small baskets, medium carts, and overflowing carts.
            tier = int(rng.integers(3))
            if tier == 0:
                items = int(rng.integers(3, 9))
            elif tier == 1:
                items = int(rng.integers(10, 19))
            else:
                items = int(rng.integers(19, 29))
        shoppers.append(_make_shopper(rng, items))
    return tuple(shoppers)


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
        self.joined = 0  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        case = (options or {}).get("case", "cash-cart")
        baskets = {"cash-cart": (12, "cash"), "card-basket": (8, "card")}
        if case not in baskets:
            raise ValueError("Unknown grocery basket")
        self.items, self.payment = baskets[case]
        rng = self.np_random

        # Generate 5 realistic lanes with clear wait separation among eligible lanes.
        for _ in range(64):
            bagger_idx = int(rng.integers(2))
            assist_idx = int(
                rng.integers(5)
            )  # 0..3 puts assist light on an open lane; 4 = none
            templates = [
                ("Cashier", None, False, True, bagger_idx == 0, assist_idx == 0),
                ("Express", 10, False, True, False, assist_idx == 1),
                ("Self-checkout", None, True, True, False, assist_idx == 2),
                ("Cashier", None, False, True, bagger_idx == 1, assist_idx == 3),
                ("Cashier", None, False, False, False, False),
            ]
            built = []
            for name, limit, card_only, is_open, has_bagger, assist in templates:
                queue = (
                    _sample_queue(
                        rng, item_limit=limit, self_checkout=name == "Self-checkout"
                    )
                    if is_open
                    else ()
                )
                built.append(
                    Lane(
                        name=name,
                        item_limit=limit,
                        card_only=card_only,
                        open=is_open,
                        queue=queue,
                        has_bagger=has_bagger,
                        assist_light=assist,
                    )
                )
            eligible_waits = sorted(
                lane.wait for lane in built if lane.accepts(self.items, self.payment)
            )
            open_waits = [lane.wait for lane in built if lane.open]
            if (
                len(set(open_waits)) == len(open_waits)
                and len(eligible_waits) >= 2
                and eligible_waits[1] - eligible_waits[0] >= 35
            ):
                break

        self.lanes = [built[i] for i in rng.permutation(LANES)]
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
        image = Image.new("RGB", (WIDTH, HEIGHT), "#e6e1d5")
        draw = ImageDraw.Draw(image)
        ink = "#1c2824"
        header_bg = "#193a2f"
        open_green = "#26724c"
        express_amber = "#c97a16"
        self_blue = "#286299"
        closed_gray = "#5c6260"
        alert_amber = "#f5b014"
        join_orange = "#c24b24"

        def label(x, y, text, size, color=ink, bold=False, anchor="la"):
            draw.text(
                (x, y), text, font=label_font(size, bold), fill=color, anchor=anchor
            )

        # Subtle tiled supermarket floor background below the header.
        for gy in range(54, HEIGHT, 24):
            for gx in range(0, WIDTH, 24):
                if ((gx // 24) + (gy // 24)) % 2 == 0:
                    draw.rectangle((gx, gy, gx + 23, gy + 23), fill="#ded8ca")

        # Top storefront header bar with your basket & payment badge.
        draw.rectangle((0, 0, WIDTH, 54), fill=header_bg)
        label(18, 27, "Grocery checkout", 25, "white", True, anchor="lm")

        # Your basket/cart summary pill.
        draw.rounded_rectangle(
            (460, 10, 710, 44), 7, fill="#244f40", outline="#487c68", width=1
        )
        # Small basket/cart icon.
        if self.items > 10:
            draw.rectangle((474, 18, 496, 33), outline="#f4efe2", width=2)
            draw.line((470, 18, 474, 18), fill="#f4efe2", width=2)
            draw.ellipse((476, 34, 481, 39), fill="#f4efe2")
            draw.ellipse((490, 34, 495, 39), fill="#f4efe2")
        else:
            draw.polygon([(474, 21), (496, 21), (493, 35), (477, 35)], fill="#d9534f")
            draw.arc((478, 13, 492, 24), 180, 360, fill="#f4efe2", width=2)
        label(
            506,
            27,
            f"Your basket: {self.items} items",
            16,
            "#f7f4ec",
            True,
            anchor="lm",
        )

        # Payment method pill.
        pay_fill = "#2a699e" if self.payment == "card" else "#367343"
        draw.rounded_rectangle(
            (724, 10, 944, 44),
            7,
            fill=pay_fill,
            outline="#8cc4a0" if self.payment == "cash" else "#8ab8e6",
            width=1,
        )
        if self.payment == "card":
            draw.rounded_rectangle((738, 18, 762, 35), 3, fill="#e8f1fa")
            draw.rectangle((742, 23, 749, 28), fill="#d4a63a")
        else:
            draw.rectangle(
                (738, 19, 762, 34), fill="#b9e3be", outline="#1d4d27", width=1
            )
            draw.ellipse((747, 23, 753, 30), fill="#2d6e3a")
        label(772, 27, f"Paying with {self.payment}", 16, "white", True, anchor="lm")

        # Draw each of the 5 supermarket checkout aisles.
        lane_w = 180
        gap = 9
        left_margin = (WIDTH - (LANES * lane_w + (LANES - 1) * gap)) // 2

        for number, lane in enumerate(self.lanes, 1):
            x0 = left_margin + (number - 1) * (lane_w + gap)
            x1 = x0 + lane_w
            cx = (x0 + x1) // 2

            # Aisle floor border.
            draw.rectangle(
                (x0, 58, x1, 404), fill="#ece7db", outline="#bfb8a8", width=1
            )

            # Overhead lane lightbox gantry (y = 60..112).
            if not lane.open:
                sign_color = closed_gray
                rule_text = "LANE CLOSED"
                sub_text = "No cashier"
            elif lane.item_limit is not None:
                sign_color = express_amber
                rule_text = f"EXPRESS · {lane.item_limit} MAX"
                sub_text = "Cash or card"
            elif lane.card_only:
                sign_color = self_blue
                rule_text = "SELF-CHECKOUT"
                sub_text = "Card only"
            else:
                sign_color = open_green
                rule_text = "CASHIER LANE"
                sub_text = "Any size · Cash/card"

            # Overhead sign housing.
            draw.rounded_rectangle(
                (x0 + 4, 60, x1 - 4, 112), 6, fill="#242927", outline="#3c4441", width=1
            )
            # Lit lane number bulb box on left.
            lamp_fill = "#eefae8" if lane.open else "#424846"
            lamp_ink = "#183d29" if lane.open else "#888e8b"
            draw.rounded_rectangle((x0 + 9, 66, x0 + 41, 106), 5, fill=lamp_fill)
            label(x0 + 25, 86, str(number), 22, lamp_ink, True, anchor="mm")

            # Rule strip on right side of overhead sign.
            draw.rounded_rectangle((x0 + 46, 65, x1 - 9, 86), 4, fill=sign_color)
            label(x0 + 51, 75, rule_text, 11, "white", True, anchor="lm")
            label(x0 + 51, 97, sub_text, 11, "#d8ddd9", False, anchor="lm")

            # Checkout counter, conveyor belt, and staff / kiosk (y = 116..184).
            if lane.name == "Self-checkout":
                # Self-checkout kiosk on left, bagging scale on right.
                draw.rounded_rectangle(
                    (x0 + 10, 120, x0 + 78, 178),
                    5,
                    fill="#586978",
                    outline="#37434d",
                    width=2,
                )
                draw.rectangle(
                    (x0 + 16, 127, x0 + 52, 152),
                    fill="#7ec4eb",
                    outline="#284b63",
                    width=1,
                )
                draw.rectangle(
                    (x0 + 56, 130, x0 + 72, 168), fill="#333c44"
                )  # scanner bed
                draw.rounded_rectangle(
                    (x0 + 84, 126, x1 - 10, 174),
                    4,
                    fill="#c4c8cc",
                    outline="#7f868c",
                    width=1,
                )
                label(x0 + 127, 150, "BAG SCALE", 10, "#434a50", True, anchor="mm")
            else:
                # Counter cabinet + dark rubber conveyor belt.
                draw.rounded_rectangle(
                    (x0 + 10, 118, x0 + 78, 182),
                    4,
                    fill="#7c8782",
                    outline="#4a5450",
                    width=1,
                )
                # Black conveyor belt strip.
                draw.rectangle((x0 + 15, 130, x0 + 52, 178), fill="#2c3130")
                # Scanner glass + POS register monitor.
                draw.rectangle((x0 + 18, 121, x0 + 48, 129), fill="#95c5cf")
                draw.rectangle(
                    (x0 + 55, 123, x0 + 73, 138),
                    fill="#2a363c",
                    outline="#161d20",
                    width=1,
                )
                # Items currently on conveyor belt if open.
                if lane.open and lane.queue:
                    belt_items = min(5, max(2, lane.queue[0].items // 4))
                    for bi in range(belt_items):
                        col = GROCERY_COLORS[(number + bi) % len(GROCERY_COLORS)]
                        by = 134 + bi * 8
                        draw.rectangle(
                            (
                                x0 + 21 + (bi % 2) * 10,
                                by,
                                x0 + 34 + (bi % 2) * 10,
                                by + 6,
                            ),
                            fill=col,
                        )

                # Cashier standing beside register (if open).
                if lane.open:
                    self._draw_worker(draw, x0 + 102, 148, apron="#256d47")
                    label(x0 + 102, 173, "Cashier", 9, "#33473d", True, anchor="mm")
                    if lane.has_bagger:
                        self._draw_worker(draw, x0 + 148, 148, apron="#2d8659")
                        # Paper grocery bag beside bagger.
                        draw.rectangle(
                            (x0 + 162, 148, x0 + 173, 162),
                            fill="#c79b63",
                            outline="#7a582e",
                            width=1,
                        )
                        label(x0 + 148, 173, "+Bagger", 9, "#1f613f", True, anchor="mm")

            # Flashing amber assist beacon (price check / attendant delay) on counter pole.
            if lane.open and lane.assist_light:
                bx, by = x0 + 64, 156
                draw.ellipse((bx - 12, by - 12, bx + 12, by + 12), fill="#fce28b")
                draw.ellipse(
                    (bx - 8, by - 8, bx + 8, by + 8),
                    fill=alert_amber,
                    outline="#a86800",
                    width=2,
                )
                draw.rounded_rectangle(
                    (x0 + 43, 169, x0 + 85, 181),
                    3,
                    fill="#f5b014",
                    outline="#8c5400",
                    width=1,
                )
                label(x0 + 64, 175, "ASSIST", 8, "#3d2200", True, anchor="mm")

            # Queue area (y = 186..396).
            if not lane.open:
                # Diagonal red-and-white closed stanchion belt across aisle.
                draw.line((x0 + 14, 210, x1 - 14, 246), fill="#b8342a", width=6)
                draw.line((x0 + 14, 246, x1 - 14, 210), fill="#b8342a", width=6)
                draw.rounded_rectangle(
                    (x0 + 26, 215, x1 - 26, 241),
                    4,
                    fill="#fff6f2",
                    outline="#b8342a",
                    width=2,
                )
                label(cx, 228, "CLOSED", 13, "#b8342a", True, anchor="mm")
            else:
                # Draw each waiting shopper in line from front (near belt) to back.
                for idx, shopper in enumerate(lane.queue):
                    sy = 194 + idx * 51
                    self._draw_shopper(
                        draw, x0 + 16, sy, shopper, seed_offset=number * 13 + idx * 7
                    )

            # Bottom lane floor tag & post-decision reveal.
            tag_bg = join_orange if self.joined == number else "#d5cfc1"
            tag_fg = "white" if self.joined == number else "#2d3531"
            draw.rounded_rectangle((x0, 406, x1, 427), 4, fill=tag_bg)
            if self.joined is not None and lane.open:
                reveal_text = f"LANE {number} · {_format_duration(lane.wait)}"
                if self.joined == number:
                    reveal_text = f"JOINED {number} · {_format_duration(lane.wait)}"
                label(cx, 416, reveal_text, 11, tag_fg, True, anchor="mm")
            elif self.joined == number:
                label(
                    cx,
                    416,
                    f"JOINED LANE {number} (CLOSED)",
                    10,
                    tag_fg,
                    True,
                    anchor="mm",
                )
            else:
                label(cx, 416, f"LANE {number}", 12, tag_fg, True, anchor="mm")

        return np.asarray(image)

    @staticmethod
    def _draw_worker(draw: ImageDraw.ImageDraw, cx: int, cy: int, *, apron: str):
        # Shoulders / green store apron.
        draw.rounded_rectangle(
            (cx - 12, cy - 6, cx + 12, cy + 12),
            5,
            fill=apron,
            outline="#183a27",
            width=1,
        )
        # Head.
        draw.ellipse(
            (cx - 7, cy - 15, cx + 7, cy - 1),
            fill="#e6be98",
            outline="#5c4330",
            width=1,
        )
        draw.arc((cx - 7, cy - 15, cx + 7, cy - 3), 180, 360, fill="#3b2d23", width=3)

    @staticmethod
    def _draw_shopper(
        draw: ImageDraw.ImageDraw, x: int, y: int, shopper: Shopper, *, seed_offset: int
    ):
        # Shopper figure on left-center pushing a cart or holding a basket.
        px, py = x + 22, y + 22
        draw.rounded_rectangle(
            (px - 11, py - 8, px + 11, py + 11),
            6,
            fill=shopper.shirt,
            outline="#262c30",
            width=1,
        )
        draw.ellipse(
            (px - 7, py - 15, px + 7, py - 1),
            fill="#e4bc96",
            outline="#4a382c",
            width=1,
        )
        draw.pieslice((px - 7, py - 15, px + 7, py - 3), 180, 360, fill=shopper.hair)

        if shopper.uses_cart:
            # Wire shopping cart next to the shopper, filled proportionally to item count.
            cx0, cy0, cx1, cy1 = x + 42, y + 4, x + 136, y + 40
            # Handle bar & wheels.
            draw.line((px + 10, py - 2, cx0, cy0 + 18), fill="#525a60", width=3)
            draw.rectangle(
                (cx0, cy0, cx1, cy1), fill="#d6dbe0", outline="#68727a", width=2
            )
            for wx in (cx0 + 10, cx1 - 14):
                draw.ellipse((wx, cy1 - 2, wx + 6, cy1 + 4), fill="#33383c")
            # Fill interior with grocery item swatches proportional to shopper.items (9..28).
            cols, rows = 7, 3
            slots = cols * rows
            filled = min(slots, max(6, round(shopper.items * slots / 26)))
            cell_w = (cx1 - cx0 - 8) // cols
            cell_h = (cy1 - cy0 - 6) // rows
            for k in range(filled):
                r, c = divmod(k, cols)
                ix0 = cx0 + 4 + c * cell_w
                iy0 = cy0 + 3 + r * cell_h
                color = GROCERY_COLORS[(seed_offset + k * 3) % len(GROCERY_COLORS)]
                draw.rectangle(
                    (ix0, iy0, ix0 + cell_w - 2, iy0 + cell_h - 2), fill=color
                )
            # Subtle metallic wire crosshatch on top of cart.
            for gx in range(cx0 + 16, cx1, 16):
                draw.line((gx, cy0, gx, cy1), fill="#88929b", width=1)
        else:
            # Compact red handheld shopping basket with visible items (2..8 items).
            bx0, by0, bx1, by1 = x + 46, y + 12, x + 98, y + 36
            draw.rounded_rectangle(
                (bx0, by0, bx1, by1), 4, fill="#c94a44", outline="#7d2521", width=2
            )
            draw.arc(
                (bx0 + 8, by0 - 8, bx1 - 8, by0 + 8), 180, 360, fill="#3b3f42", width=2
            )
            filled = min(8, max(2, shopper.items))
            for k in range(filled):
                r, c = divmod(k, 4)
                ix0 = bx0 + 5 + c * 11
                iy0 = by0 + 4 + r * 9
                color = GROCERY_COLORS[(seed_offset + k * 5) % len(GROCERY_COLORS)]
                draw.rectangle((ix0, iy0, ix0 + 8, iy0 + 7), fill=color)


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
