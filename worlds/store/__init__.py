"""Buy the right thing from an online store: listings, product pages, delivery and a cart."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .page import HEIGHT, WIDTH, draw

PER_PAGE, PAGES = 6, 4
LIMIT = 80  # clicks before the session times out
MOVES = (
    *(f"open {n}" for n in range(1, PER_PAGE + 1)),
    "next page",
    "previous page",
    "sort by price",
    "back",
    "option 1",
    "option 2",
    "option 3",
    "add to cart",
    "cart",
    "remove 1",
    "remove 2",
    "remove 3",
    "standard delivery",
    "express delivery",
    "place order",
)
# What is sold: the measured spec, its unit and sizes, and a feature some models have.
GOODS = {
    "electric kettle": (
        "capacity",
        "L",
        (1.0, 1.2, 1.5, 1.7, 2.0),
        "temperature control",
    ),
    "backpack": ("volume", "L", (15, 20, 25, 30, 40), "waterproof fabric"),
    "wireless headphones": ("battery", "h", (20, 30, 40, 50, 60), "noise cancelling"),
    "desk lamp": (
        "brightness",
        "lm",
        (400, 600, 800, 1000, 1200),
        "a USB charging port",
    ),
    "power bank": ("charge", "Ah", (5, 10, 15, 20, 30), "fast charging"),
}
BRANDS = (
    "Aldera", "Brimo", "Corvin", "Dunmore", "Elstra", "Fennick", "Galvo", "Hartwell",
    "Inari", "Jorvik", "Kestrel", "Lumen", "Marlow", "Norvell", "Orsett", "Pellham",
    "Quill", "Rookby", "Sablon", "Thorne", "Ulverly", "Vantry", "Wexcombe", "Yarrow",
)  # fmt: skip
STARS, REVIEWS = 4.0, 50  # the least a listing may be rated, and by how many people


def catalogue(rng, noun):
    """Twenty-four listings for one search, each sold in three sizes, in the store's order."""
    _, _, sizes, _ = GOODS[noun]
    listings = []
    for brand in rng.permutation(BRANDS):
        step = int(rng.integers(len(sizes) - 2))
        feature = bool(rng.random() < 0.5)
        price = 12 + 6 * step + 8 * feature + int(rng.integers(0, 15))
        rises = np.cumsum([0, *rng.integers(4, 13, 2)])
        listings.append(
            {
                "brand": str(brand),
                "options": [
                    (sizes[step + k], round(float(price + rises[k]) - 0.01, 2))
                    for k in range(3)
                ],
                "feature": feature,
                "stars": round(
                    float(rng.choice([3.2, 3.6, 3.9, 4.1, 4.3, 4.5, 4.7])), 1
                ),
                "reviews": int(rng.choice([4, 18, 37, 64, 120, 310, 890, 2140])),
                "stock": bool(rng.random() < 0.85),
                "sponsored": False,
                "standard": (
                    float(rng.choice([0, 3.99, 5.99, 8.99, 11.99])),
                    int(rng.integers(3, 9)),
                ),
                "express": (
                    float(rng.choice([9.99, 12.99, 15.99, 19.99])),
                    int(rng.integers(1, 3)),
                ),
                "free_over": float(rng.choice([0, 0, 30, 45, 60])),
                "tint": int(rng.integers(1 << 30)),
            }
        )
    for i in rng.choice(len(listings), 2, replace=False):
        listings[i]["sponsored"] = True
    return sorted(listings, key=lambda item: not item["sponsored"])


def delivery(item, speed, subtotal):
    """What that delivery costs on an order of that size, and how many days it takes."""
    cost, days = item[speed]
    if speed == "standard" and item["free_over"] and subtotal >= item["free_over"]:
        cost = 0.0
    return cost, days


class Store(gym.Env):
    """A web store seen as screenshots, worked with a fixed set of clicks.

    The observation is the page you are on: search results (six listings a page, counted
    in reading order), a product page with its sizes, specs, reviews and delivery options, or the
    cart. ``info["brief"]`` says what to buy. Actions index ``Store.MOVES``; a click that
    the page does not offer does nothing but still counts. You win by placing an order for
    one listing that meets the brief at the lowest total the store allows.
    """

    MOVES = MOVES
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 2}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(MOVES))
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.reason = "unstarted"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        while True:
            self.noun = str(rng.choice(list(GOODS)))
            sizes = GOODS[self.noun][2]
            self.size = sizes[int(rng.integers(1, 4))]
            self.feature = bool(rng.random() < 0.6)
            self.days = int(rng.integers(2, 6))
            self.listings = catalogue(rng, self.noun)
            totals = sorted(t for t in map(self.best, self.listings) if t is not None)
            # One clear answer, which is not an advert and has cheaper-looking rivals.
            if len(totals) >= 4 and totals[1] - totals[0] >= 1:
                answer = self.answer()
                lower = sum(
                    item["stock"] and item["options"][0][1] < answer["options"][0][1]
                    for item in self.listings
                )
                if lower >= 5 and not answer["sponsored"]:
                    break
        self.order = list(range(len(self.listings)))
        self.page, self.viewing, self.option, self.screen = 0, None, 0, "results"
        self.cart, self.speed, self.clicks = [], "standard", 0
        self.reason = "shopping"
        return self.render(), self.info()

    def fits(self, item, option):
        """Whether that size of a listing is what the brief asks for, delivery aside."""
        return (
            item["stock"]
            and item["options"][option][0] >= self.size
            and (item["feature"] or not self.feature)
            and item["stars"] >= STARS
            and item["reviews"] >= REVIEWS
        )

    def ways(self, item):
        """Every (total, option, speed) of this listing that meets the brief."""
        return [
            (round(price + delivery(item, speed, price)[0], 2), option, speed)
            for option, (_, price) in enumerate(item["options"])
            if self.fits(item, option)
            for speed in ("standard", "express")
            if item[speed][1] <= self.days
        ]

    def best(self, item):
        """The lowest total that gets a fitting size of this listing here in time, or None."""
        return min((total for total, _, _ in self.ways(item)), default=None)

    def answer(self):
        return min(
            (item for item in self.listings if self.best(item) is not None),
            key=self.best,
        )

    def brief(self):
        spec, unit, _, feature = GOODS[self.noun]
        extra = f" and {feature}" if self.feature else ""
        pair = "pair of " if self.noun.endswith("s") else ""
        return (
            f"Buy one {pair}{self.noun} with a {spec} of at least {self.size:g} {unit}{extra}, "
            f"rated {STARS:g} stars or higher by at least {REVIEWS} reviewers, delivered "
            f"within {self.days} days, for the lowest total including delivery."
        )

    def bill(self):
        """Items, delivery, total and days for the cart with the chosen delivery."""
        items = [self.listings[i] for i, _ in self.cart]
        subtotal = round(
            sum(self.listings[i]["options"][o][1] for i, o in self.cart), 2
        )
        sent = [delivery(item, self.speed, subtotal) for item in items]
        cost = round(sum(c for c, _ in sent), 2)
        return (
            subtotal,
            cost,
            round(subtotal + cost, 2),
            max((d for _, d in sent), default=0),
        )

    def info(self):
        return {
            "reason": self.reason,
            "brief": self.brief(),
            "screen": self.screen,
            "clicks_left": LIMIT - self.clicks,
            "success": self.reason == "best order",
        }

    def shown(self):
        """The listings on the results page in view."""
        return self.order[self.page * PER_PAGE : (self.page + 1) * PER_PAGE]

    def state(self):
        return {
            "screen": self.screen,
            "noun": self.noun,
            "goods": GOODS[self.noun],
            "listings": self.listings,
            "shown": self.shown(),
            "page": self.page,
            "pages": PAGES,
            "sorted": self.order != list(range(len(self.listings))),
            "viewing": self.viewing,
            "option": self.option,
            "cart": self.cart,
            "speed": self.speed,
            "bill": self.bill(),
            "brief": self.brief(),
            "reason": self.reason,
        }

    def step(self, action):
        if self.reason != "shopping":
            raise RuntimeError("Start a new visit before clicking")
        if not self.action_space.contains(action):
            raise ValueError(f"Use 0 to {len(MOVES) - 1}, an index into Store.MOVES")
        move = MOVES[int(action)]
        self.clicks += 1
        word, _, number = move.partition(" ")
        if word == "open" and self.screen == "results":
            self.viewing, self.screen = self.shown()[int(number) - 1], "product"
            self.option = 0
        elif move == "next page" and self.screen == "results":
            self.page = min(self.page + 1, PAGES - 1)
        elif move == "previous page" and self.screen == "results":
            self.page = max(self.page - 1, 0)
        elif move == "sort by price" and self.screen == "results":
            adverts = [i for i in self.order if self.listings[i]["sponsored"]]
            rest = [i for i in range(len(self.listings)) if i not in adverts]
            rest.sort(key=lambda i: self.listings[i]["options"][0][1])
            self.order, self.page = sorted(adverts) + rest, 0
        elif move == "back" and self.screen != "results":
            self.screen = "results"
        elif word == "option" and self.screen == "product":
            self.option = int(number) - 1
        elif move == "add to cart" and self.screen == "product":
            if self.listings[self.viewing]["stock"] and len(self.cart) < 3:
                self.cart.append((self.viewing, self.option))
        elif move == "cart":
            self.screen = "cart"
        elif (
            word == "remove" and self.screen == "cart" and int(number) <= len(self.cart)
        ):
            del self.cart[int(number) - 1]
        elif move.endswith("delivery") and self.screen == "cart":
            self.speed = word
        elif move == "place order" and self.screen == "cart" and self.cart:
            self.reason, self.screen = self.grade(), "done"
        if self.reason == "shopping" and self.clicks >= LIMIT:
            self.reason, self.screen = "no order placed", "done"
        done = self.reason != "shopping"
        return self.render(), float(self.info()["success"]), done, False, self.info()

    def grade(self):
        if len(self.cart) != 1:
            return "ordered more than one item"
        index, option = self.cart[0]
        item = self.listings[index]
        _, _, total, days = self.bill()
        if not self.fits(item, option):
            return "not what was asked for"
        if days > self.days:
            return "arrives late"
        if total > self.best(self.answer()):
            return "costs more than needed"
        return "best order"

    def render(self):
        return np.asarray(draw(self.state()))


def solve(env):
    """The reference shopper, who knows the catalogue: open the answer and order it."""
    item = env.answer()
    place = env.order.index(env.listings.index(item))
    _, option, speed = min(env.ways(item))
    moves = ["next page"] * (place // PER_PAGE) + [f"open {place % PER_PAGE + 1}"]
    moves += [
        f"option {option + 1}",
        "add to cart",
        "cart",
        f"{speed} delivery",
        "place order",
    ]
    return [MOVES.index(move) for move in moves]


def replay(seed, actions):
    """Regrade a saved visit from its seed and clicks (numbers or names) alone."""
    env = Store()
    frame, info = env.reset(seed=seed)
    for action in actions:
        if env.reason != "shopping":
            break
        if isinstance(action, str):
            action = MOVES.index(action)
        frame, _, _, _, info = env.step(action)
    return frame, info
