"""Cottage Cheese Bowl: cook, rest, prep and layer a hot-and-cold bowl without curdling or burning."""

from __future__ import annotations

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .render import HEIGHT, WIDTH, render_kitchen

LIMIT = 18

MOVES = (
    "scoop_creamy",
    "scoop_lean",
    "drain_bowl",
    "pan_item_a",
    "pan_item_b",
    "heat_low",
    "heat_med",
    "heat_high",
    "rest_pan",
    "plate_pan",
    "prep_fresh",
    "plate_fresh",
    "add_finish",
    "serve",
)

RECIPES = (
    {
        "name": "Crispy Chili-Egg Cottage Bowl",
        "base": "creamy",
        "skillet_a": "jammy egg",
        "skillet_b": "smoky bacon",
        "skillet_target": "jammy egg",
        "fresh": "avocado",
        "finish": "chili crisp",
        "doneness_min": 4,
        "doneness_max": 5,
        "burn_at": 7,
        "temp_min": 52,
        "temp_max": 74,
        "curdle_temp": 78,
    },
    {
        "name": "Warm Honey-Peach Crunch Bowl",
        "base": "lean",
        "skillet_a": "garlic mushrooms",
        "skillet_b": "spiced peaches",
        "skillet_target": "spiced peaches",
        "fresh": "blueberries",
        "finish": "hot honey",
        "doneness_min": 4,
        "doneness_max": 6,
        "burn_at": 8,
        "temp_min": 50,
        "temp_max": 72,
        "curdle_temp": 76,
    },
    {
        "name": "Roasted Tomato & Chive Cottage Bowl",
        "base": "creamy",
        "skillet_a": "cherry tomatoes",
        "skillet_b": "spiced peaches",
        "skillet_target": "cherry tomatoes",
        "fresh": "chives",
        "finish": "everything seasoning",
        "doneness_min": 5,
        "doneness_max": 6,
        "burn_at": 8,
        "temp_min": 54,
        "temp_max": 74,
        "curdle_temp": 78,
    },
    {
        "name": "Smoky Bacon & Cucumber Cottage Bowl",
        "base": "lean",
        "skillet_a": "jammy egg",
        "skillet_b": "smoky bacon",
        "skillet_target": "smoky bacon",
        "fresh": "cucumber",
        "finish": "toasted walnuts",
        "doneness_min": 5,
        "doneness_max": 6,
        "burn_at": 8,
        "temp_min": 52,
        "temp_max": 74,
        "curdle_temp": 78,
    },
    {
        "name": "Garlic Mushroom & Avocado Bowl",
        "base": "creamy",
        "skillet_a": "garlic mushrooms",
        "skillet_b": "cherry tomatoes",
        "skillet_target": "garlic mushrooms",
        "fresh": "avocado",
        "finish": "toasted walnuts",
        "doneness_min": 4,
        "doneness_max": 6,
        "burn_at": 8,
        "temp_min": 52,
        "temp_max": 74,
        "curdle_temp": 78,
    },
)

HEAT_PROFILE = {
    "heat_low": ("low", 12, 1),
    "heat_med": ("med", 22, 2),
    "heat_high": ("high", 36, 3),
}


class CottageBowl(gym.Env):
    """Assemble a hot-and-cold cottage cheese bowl with thermal, doneness and layering rules."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 2}
    MOVES = MOVES

    def __init__(self, render_mode: str | None = None):
        self.render_mode = render_mode
        self.observation_space = spaces.Box(
            0, 255, shape=(HEIGHT, WIDTH, 3), dtype=np.uint8
        )
        self.action_space = spaces.Discrete(len(MOVES))
        self.done = True
        self._reset_state = False
        self._frame = None

    def _state_dict(self) -> dict:
        return {
            "recipe": self.recipe,
            "watery": self.watery,
            "steps": self.steps,
            "limit": LIMIT,
            "burner": self.burner,
            "pan_item": self.pan_item,
            "pan_temp": self.pan_temp,
            "pan_doneness": self.pan_doneness,
            "bowl_base": self.bowl_base,
            "bowl_watery": self.bowl_watery,
            "curdled": self.curdled,
            "plated_pan": self.plated_pan,
            "plated_pan_burnt": self.plated_pan_burnt,
            "plated_pan_temp": self.plated_pan_temp,
            "plated_pan_doneness": self.plated_pan_doneness,
            "fresh_prepped": self.fresh_prepped,
            "plated_fresh": self.plated_fresh,
            "plated_finish": self.plated_finish,
            "soggy_finish": self.soggy_finish,
            "layers": list(self.layers),
            "status": self.status,
        }

    def _render_frame(self) -> np.ndarray:
        self._frame = np.asarray(render_kitchen(self._state_dict()), dtype=np.uint8)
        return self._frame

    def _info(self, success: bool = False, reason: str = "cooking") -> dict:
        return {
            "recipe": self.recipe["name"],
            "steps": self.steps,
            "steps_left": LIMIT - self.steps,
            "pan_item": self.pan_item,
            "pan_temp": self.pan_temp,
            "pan_doneness": self.pan_doneness,
            "bowl_base": self.bowl_base,
            "bowl_watery": self.bowl_watery,
            "fresh_prepped": self.fresh_prepped,
            "layers": list(self.layers),
            "success": success,
            "reason": reason,
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        if "recipe" in options:
            idx = int(options["recipe"]) % len(RECIPES)
        else:
            idx = int(self.np_random.integers(0, len(RECIPES)))
        self.recipe = dict(RECIPES[idx])
        # Randomly flip whether the cottage cheese tub is watery (needs draining)
        self.watery = bool(
            options["watery"]
            if "watery" in options
            else self.np_random.integers(0, 2) == 1
        )
        self.steps = 0
        self.done = False
        self._reset_state = True

        self.burner = "off"
        self.pan_item: str | None = None
        self.pan_temp = 22
        self.pan_doneness = 0

        self.bowl_base: str | None = None
        self.bowl_watery = False
        self.curdled = False
        self.plated_pan: str | None = None
        self.plated_pan_burnt = False
        self.plated_pan_temp: int | None = None
        self.plated_pan_doneness: int | None = None
        self.fresh_prepped = False
        self.plated_fresh = False
        self.plated_fresh_raw = False
        self.plated_finish = False
        self.soggy_finish = False
        self.layers: list[str] = []
        self.status = "Order up! Check the ticket and assemble the cottage cheese bowl."

        return self._render_frame(), self._info()

    def _ambient_cool(self, amount: int = 8):
        """If something is sitting in the pan while doing another action, it cools slightly."""
        if self.pan_item is not None:
            self.burner = "off"
            self.pan_temp = max(22, self.pan_temp - amount)

    def _grade(self) -> tuple[bool, str]:
        r = self.recipe
        if self.bowl_base is None:
            return False, "no cottage cheese base in bowl"
        if self.bowl_base != r["base"]:
            return (
                False,
                f"wrong cottage cheese base ({self.bowl_base}, wanted {r['base']})",
            )
        if self.bowl_watery:
            return False, "cottage cheese was not drained"
        if self.curdled:
            return False, "hot skillet topping curdled the cottage cheese"
        if self.plated_pan is None:
            return False, "missing cooked skillet topping"
        if self.plated_pan != r["skillet_target"]:
            return False, f"wrong skillet topping ({self.plated_pan})"
        if self.plated_pan_burnt or (
            self.plated_pan_doneness is not None
            and self.plated_pan_doneness >= r["burn_at"]
        ):
            return False, "skillet topping was burnt"
        if (
            self.plated_pan_doneness is None
            or self.plated_pan_doneness < r["doneness_min"]
        ):
            return False, "skillet topping was undercooked"
        if self.plated_pan_doneness > r["doneness_max"]:
            return False, "skillet topping was overcooked"
        if self.plated_pan_temp is None or self.plated_pan_temp < r["temp_min"]:
            return False, "skillet topping cooled down too much before plating"
        if self.plated_pan_temp > r["temp_max"]:
            return False, "skillet topping was plated too hot"
        if not self.plated_fresh:
            return False, f"missing fresh {r['fresh']}"
        if self.plated_fresh_raw:
            return False, f"{r['fresh']} was not prepped before plating"
        if not self.plated_finish:
            return False, f"missing finisher ({r['finish']})"
        if self.soggy_finish:
            return False, f"{r['finish']} added too early and got soggy"
        expected_order = [
            f"{r['base']} cottage cheese",
            r["skillet_target"],
            r["fresh"],
            r["finish"],
        ]
        if self.layers != expected_order:
            return False, f"wrong layering order: {self.layers}"
        return True, "perfect cottage cheese bowl"

    def step(self, action):
        if not self._reset_state or self.done:
            raise RuntimeError("Call reset() before stepping or after episode end.")
        move = MOVES[int(action)]
        self.steps += 1
        r = self.recipe

        if move == "scoop_creamy":
            self._ambient_cool()
            if self.bowl_base is None:
                self.bowl_base = "creamy"
                self.bowl_watery = self.watery
                self.layers.append("creamy cottage cheese")
                self.status = "Scooped creamy cottage cheese into the bowl."
            else:
                self.status = "Bowl already has a cottage cheese base."
        elif move == "scoop_lean":
            self._ambient_cool()
            if self.bowl_base is None:
                self.bowl_base = "lean"
                self.bowl_watery = self.watery
                self.layers.append("lean cottage cheese")
                self.status = "Scooped lean cottage cheese into the bowl."
            else:
                self.status = "Bowl already has a cottage cheese base."
        elif move == "drain_bowl":
            self._ambient_cool()
            if self.bowl_base is None:
                self.status = "Nothing in the bowl to drain yet."
            elif self.bowl_watery:
                self.bowl_watery = False
                self.status = "Drained excess whey from the cottage cheese."
            else:
                self.status = "Cottage cheese is already thick and drained."
        elif move == "pan_item_a":
            self.burner = "off"
            self.pan_item = r["skillet_a"]
            self.pan_temp = 22
            self.pan_doneness = 0
            self.status = f"Put {self.pan_item} into the skillet."
        elif move == "pan_item_b":
            self.burner = "off"
            self.pan_item = r["skillet_b"]
            self.pan_temp = 22
            self.pan_doneness = 0
            self.status = f"Put {self.pan_item} into the skillet."
        elif move in HEAT_PROFILE:
            level, dtemp, ddone = HEAT_PROFILE[move]
            self.burner = level
            if self.pan_item is None:
                self.status = f"Heated empty pan on {level}."
            else:
                self.pan_temp = min(130, self.pan_temp + dtemp)
                self.pan_doneness = min(r["burn_at"] + 2, self.pan_doneness + ddone)
                self.status = (
                    f"Cooked {self.pan_item} on {level} -> "
                    f"{self.pan_temp}°C, doneness {self.pan_doneness}."
                )
        elif move == "rest_pan":
            self.burner = "off"
            if self.pan_item is None:
                self.status = "Rested empty pan."
            else:
                self.pan_temp = max(22, self.pan_temp - 14)
                self.status = (
                    f"Rested {self.pan_item} off heat -> cooled to {self.pan_temp}°C."
                )
        elif move == "plate_pan":
            self.burner = "off"
            if self.pan_item is None:
                self.status = "Nothing in the skillet to plate."
            else:
                self.plated_pan = self.pan_item
                self.plated_pan_temp = self.pan_temp
                self.plated_pan_doneness = self.pan_doneness
                self.plated_pan_burnt = self.pan_doneness >= r["burn_at"]
                if self.bowl_base is not None and self.pan_temp > r["curdle_temp"]:
                    self.curdled = True
                if self.plated_finish:
                    self.soggy_finish = True
                self.layers.append(self.pan_item)
                self.status = (
                    f"Plated {self.pan_item} at {self.pan_temp}°C "
                    f"(doneness {self.pan_doneness})."
                )
                self.pan_item = None
                self.pan_temp = 22
                self.pan_doneness = 0
        elif move == "prep_fresh":
            self._ambient_cool()
            self.fresh_prepped = True
            self.status = f"Prepped {r['fresh']} on the cutting board."
        elif move == "plate_fresh":
            self._ambient_cool()
            if not self.plated_fresh:
                self.plated_fresh = True
                self.plated_fresh_raw = not self.fresh_prepped
                if self.plated_finish:
                    self.soggy_finish = True
                self.layers.append(r["fresh"])
                self.status = f"Added {r['fresh']} to the bowl."
            else:
                self.status = f"{r['fresh']} is already in the bowl."
        elif move == "add_finish":
            self._ambient_cool()
            if not self.plated_finish:
                self.plated_finish = True
                if self.plated_pan is None or not self.plated_fresh:
                    self.soggy_finish = True
                self.layers.append(r["finish"])
                self.status = f"Finished bowl with {r['finish']}."
            else:
                self.status = f"{r['finish']} is already on the bowl."
        elif move == "serve":
            ok, reason = self._grade()
            self.done = True
            self.status = f"Served: {reason}."
            return (
                self._render_frame(),
                1.0 if ok else 0.0,
                True,
                False,
                self._info(success=ok, reason=reason),
            )

        if self.steps >= LIMIT:
            self.done = True
            self.status = "Ran out of time before serving."
            return (
                self._render_frame(),
                0.0,
                False,
                True,
                self._info(success=False, reason="out of time"),
            )

        return self._render_frame(), 0.0, False, False, self._info()

    def render(self):
        return self._frame


def solve(env: CottageBowl) -> list[str]:
    """Deterministic reference cook that hits base, drain, doneness, temp and layering rules."""
    r = env.recipe
    plan: list[str] = []

    def do(move: str):
        plan.append(move)
        env.step(MOVES.index(move))

    # 1. Base + optional drain
    do("scoop_creamy" if r["base"] == "creamy" else "scoop_lean")
    if env.bowl_watery:
        do("drain_bowl")

    # 2. Load the right skillet ingredient
    do("pan_item_a" if r["skillet_target"] == r["skillet_a"] else "pan_item_b")

    # 3. Cook to doneness_min..doneness_max
    while env.pan_doneness < r["doneness_min"]:
        need = r["doneness_min"] - env.pan_doneness
        if need >= 3 and env.pan_temp + 36 <= 110:
            do("heat_high")
        elif need >= 2:
            do("heat_med")
        else:
            do("heat_low")

    # 4. Cool into [temp_min, temp_max] (prep fresh topping during cooling to save a tick)
    while env.pan_temp > r["temp_max"]:
        if not env.fresh_prepped and env.pan_temp - 8 >= r["temp_min"]:
            do("prep_fresh")
        else:
            do("rest_pan")

    # 5. Plate warm skillet item, then prepped fresh item, then finisher, then serve
    do("plate_pan")
    if not env.fresh_prepped:
        do("prep_fresh")
    do("plate_fresh")
    do("add_finish")
    do("serve")
    return plan
