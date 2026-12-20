"""Cottage Cheese Bowl: cook, interleave, rest and layer a 2-bowl hot-and-cold ticket using visual cues."""

from __future__ import annotations

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .render import HEIGHT, WIDTH, render_kitchen

LIMIT = 20

MOVES = (
    "scoop_creamy",
    "scoop_lean",
    "drain_bowl",
    "pan_item_1",
    "pan_item_2",
    "heat_low",
    "heat_med",
    "heat_high",
    "rest_pan",
    "plate_pan",
    "prep_fresh",
    "plate_fresh",
    "add_finish",
    "switch_bowl",
    "serve",
)

RECIPES = (
    {
        "name": "Crispy Chili-Egg Bowl",
        "base": "creamy",
        "skillet_target": "jammy egg",
        "sear_style": "gentle sear",
        "fresh": "avocado",
        "finish": "chili crisp",
        "doneness_min": 4,
        "doneness_max": 5,
        "burn_at": 6,
        "temp_min": 52,
        "temp_max": 74,
        "curdle_temp": 78,
    },
    {
        "name": "Warm Honey-Peach Bowl",
        "base": "lean",
        "skillet_target": "spiced peaches",
        "sear_style": "gentle sear",
        "fresh": "blueberries",
        "finish": "hot honey",
        "doneness_min": 4,
        "doneness_max": 5,
        "burn_at": 6,
        "temp_min": 50,
        "temp_max": 74,
        "curdle_temp": 78,
    },
    {
        "name": "Roasted Tomato & Chive Bowl",
        "base": "creamy",
        "skillet_target": "cherry tomatoes",
        "sear_style": "hard sear",
        "fresh": "chives",
        "finish": "everything seasoning",
        "doneness_min": 5,
        "doneness_max": 6,
        "burn_at": 7,
        "temp_min": 52,
        "temp_max": 74,
        "curdle_temp": 78,
    },
    {
        "name": "Smoky Bacon & Cucumber Bowl",
        "base": "lean",
        "skillet_target": "smoky bacon",
        "sear_style": "hard sear",
        "fresh": "cucumber",
        "finish": "toasted walnuts",
        "doneness_min": 5,
        "doneness_max": 6,
        "burn_at": 7,
        "temp_min": 52,
        "temp_max": 74,
        "curdle_temp": 78,
    },
    {
        "name": "Garlic Mushroom & Avocado Bowl",
        "base": "creamy",
        "skillet_target": "garlic mushrooms",
        "sear_style": "hard sear",
        "fresh": "avocado",
        "finish": "toasted walnuts",
        "doneness_min": 5,
        "doneness_max": 6,
        "burn_at": 7,
        "temp_min": 52,
        "temp_max": 74,
        "curdle_temp": 78,
    },
)

HEAT_PROFILE = {
    "heat_low": ("low", 14, 1),
    "heat_med": ("med", 24, 2),
    "heat_high": ("high", 38, 3),
}

CARRYOVER_TEMP = 84
PASSIVE_COOL = 16
ROOM_TEMP = 22
RESIDUAL_PAN_TEMP = 22


def _empty_bowl(watery: bool) -> dict:
    return {
        "watery": watery,
        "base": None,
        "base_watery": False,
        "curdled": False,
        "plated_pan": None,
        "plated_pan_doneness": 0,
        "plated_pan_temp": ROOM_TEMP,
        "plated_pan_burnt": False,
        "fresh_prepped": False,
        "plated_fresh": False,
        "plated_finish": False,
        "finish_soggy": False,
        "layers": [],
    }


class CottageBowl(gym.Env):
    """Assemble a 2-bowl hot-and-cold cottage cheese ticket from visual kitchen cues."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 2}

    def __init__(self, render_mode: str = "rgb_array"):
        super().__init__()
        self.render_mode = render_mode
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), np.uint8)
        self.action_space = spaces.Discrete(len(MOVES))
        self._ready = False
        self.done = False
        self.steps = 0
        self.recipes: list[dict] = [dict(RECIPES[0]), dict(RECIPES[2])]
        self.bowls: list[dict] = [_empty_bowl(True), _empty_bowl(False)]
        self.active_bowl = 0
        self._reset_state(np.random.default_rng(0))

    def _reset_state(self, rng: np.random.Generator) -> None:
        idxs = rng.choice(len(RECIPES), size=2, replace=False)
        self.recipes = [dict(RECIPES[int(idxs[0])]), dict(RECIPES[int(idxs[1])])]
        watery_flags = [bool(rng.integers(0, 2)), bool(rng.integers(0, 2))]
        if not any(watery_flags):
            watery_flags[int(rng.integers(0, 2))] = True
        self.bowls = [_empty_bowl(watery_flags[0]), _empty_bowl(watery_flags[1])]
        self.active_bowl = 0
        self.steps = 0
        self.done = False

        self.pan_item: str | None = None
        self.pan_for_bowl: int | None = None
        self.pan_temp = ROOM_TEMP
        self.pan_doneness = 0
        self.burner = "off"
        self.last_note = "Ticket up: cook and plate both bowls from visual cues."

    def _state(self) -> dict:
        return {
            "recipes": self.recipes,
            "bowls": self.bowls,
            "active_bowl": self.active_bowl,
            "steps": self.steps,
            "limit": LIMIT,
            "pan_item": self.pan_item,
            "pan_for_bowl": self.pan_for_bowl,
            "pan_temp": self.pan_temp,
            "pan_doneness": self.pan_doneness,
            "burner": self.burner,
            "last_note": self.last_note,
            "done": self.done,
        }

    def _frame(self) -> np.ndarray:
        return np.asarray(render_kitchen(self._state()), dtype=np.uint8)

    def render(self) -> np.ndarray:
        return self._frame()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._ready = True
        self._reset_state(self.np_random)
        return self._frame(), {
            "recipes": [r["name"] for r in self.recipes],
            "watery": [b["watery"] for b in self.bowls],
            "moves": list(MOVES),
            "success": False,
            "reason": "",
        }

    def _passive_pan_tick(self) -> None:
        """Burner turns off during non-heat actions; scalding pan carries over +1 doneness while cooling."""
        self.burner = "off"
        if self.pan_item is not None:
            if self.pan_temp >= CARRYOVER_TEMP:
                self.pan_doneness += 1
            self.pan_temp = max(ROOM_TEMP, self.pan_temp - PASSIVE_COOL)
        else:
            self.pan_temp = max(ROOM_TEMP, self.pan_temp - PASSIVE_COOL)

    def _grade_bowl(self, idx: int) -> tuple[bool, str]:
        recipe = self.recipes[idx]
        bowl = self.bowls[idx]
        tag = f"bowl {idx + 1}"
        if bowl["base"] is None:
            return False, f"{tag}: missing cottage cheese base"
        if bowl["base"] != recipe["base"]:
            return False, f"{tag}: wrong base ({bowl['base']}, wanted {recipe['base']})"
        if bowl["base_watery"]:
            return False, f"{tag}: whey was not drained"
        if bowl["curdled"]:
            return False, f"{tag}: cottage cheese curdled from scalding topping"
        if bowl["plated_pan"] != recipe["skillet_target"]:
            return False, (
                f"{tag}: wrong or missing skillet topping ({bowl['plated_pan']})"
            )
        if bowl["plated_pan_burnt"]:
            return False, f"{tag}: skillet topping burnt"
        if not (
            recipe["doneness_min"]
            <= bowl["plated_pan_doneness"]
            <= recipe["doneness_max"]
        ):
            return False, (
                f"{tag}: skillet doneness {bowl['plated_pan_doneness']} outside "
                f"{recipe['doneness_min']}-{recipe['doneness_max']}"
            )
        if not (recipe["temp_min"] <= bowl["plated_pan_temp"] <= recipe["temp_max"]):
            return False, (
                f"{tag}: plated at {bowl['plated_pan_temp']}C outside "
                f"{recipe['temp_min']}-{recipe['temp_max']}C"
            )
        if not bowl["plated_fresh"]:
            return False, f"{tag}: missing fresh topping ({recipe['fresh']})"
        if not bowl["plated_finish"]:
            return False, f"{tag}: missing finisher ({recipe['finish']})"
        if bowl["finish_soggy"]:
            return False, f"{tag}: finisher added before warm/fresh layers (soggy)"
        expected_layers = [
            f"{recipe['base']} cottage cheese",
            recipe["skillet_target"],
            recipe["fresh"],
            recipe["finish"],
        ]
        if bowl["layers"] != expected_layers:
            return False, f"{tag}: wrong layer order"
        return True, f"{tag}: perfect"

    def _grade(self) -> tuple[bool, str]:
        reasons = []
        for idx in (0, 1):
            ok, msg = self._grade_bowl(idx)
            if not ok:
                reasons.append(msg)
        if reasons:
            return False, "; ".join(reasons)
        return True, "both cottage cheese bowls perfect"

    def step(self, action):
        if not self._ready:
            raise RuntimeError("call reset() before step()")
        if self.done:
            raise RuntimeError("episode is finished; call reset()")
        action = int(action)
        if not 0 <= action < len(MOVES):
            raise ValueError(f"invalid action {action}")

        move = MOVES[action]
        self.steps += 1
        reward = 0.0
        terminated = False
        truncated = False
        reason = ""
        bowl = self.bowls[self.active_bowl]
        recipe = self.recipes[self.active_bowl]

        if move in HEAT_PROFILE:
            level, delta_t, delta_d = HEAT_PROFILE[move]
            self.burner = level
            if self.pan_item is None:
                self.pan_temp = min(120, self.pan_temp + delta_t)
                self.last_note = f"Heated empty pan on {level}."
            else:
                self.pan_temp = min(120, self.pan_temp + delta_t)
                self.pan_doneness += delta_d
                self.last_note = f"Seared {self.pan_item} on {level}."
        elif move == "rest_pan":
            self._passive_pan_tick()
            self.last_note = "Rested skillet off the flame."
        elif move == "switch_bowl":
            self._passive_pan_tick()
            self.active_bowl = 1 - self.active_bowl
            self.last_note = f"Switched to Bowl {self.active_bowl + 1}."
        elif move in ("scoop_creamy", "scoop_lean"):
            self._passive_pan_tick()
            kind = "creamy" if move == "scoop_creamy" else "lean"
            if bowl["base"] is None:
                bowl["base"] = kind
                bowl["base_watery"] = bowl["watery"]
                bowl["layers"].append(f"{kind} cottage cheese")
                self.last_note = (
                    f"Scooped {kind} cottage cheese into Bowl {self.active_bowl + 1}."
                )
            else:
                self.last_note = f"Bowl {self.active_bowl + 1} already has a base."
        elif move == "drain_bowl":
            self._passive_pan_tick()
            if bowl["base"] is None:
                self.last_note = f"Bowl {self.active_bowl + 1} is empty."
            elif bowl["base_watery"]:
                bowl["base_watery"] = False
                self.last_note = f"Drained whey from Bowl {self.active_bowl + 1}."
            else:
                self.last_note = f"Bowl {self.active_bowl + 1} has no excess whey."
        elif move in ("pan_item_1", "pan_item_2"):
            target_idx = 0 if move == "pan_item_1" else 1
            item = self.recipes[target_idx]["skillet_target"]
            self.burner = "off"
            self.pan_item = item
            self.pan_for_bowl = target_idx
            self.pan_doneness = 0
            self.pan_temp = RESIDUAL_PAN_TEMP
            self.last_note = f"Loaded {item} into the skillet."
        elif move == "plate_pan":
            self.burner = "off"
            if self.pan_item is None:
                self.last_note = "Skillet is empty."
            elif bowl["base"] is None:
                self.last_note = (
                    f"Scoop cottage cheese into Bowl {self.active_bowl + 1} first."
                )
            else:
                pan_recipe = (
                    self.recipes[self.pan_for_bowl]
                    if self.pan_for_bowl is not None
                    else recipe
                )
                bowl["plated_pan"] = self.pan_item
                bowl["plated_pan_doneness"] = self.pan_doneness
                bowl["plated_pan_temp"] = self.pan_temp
                bowl["plated_pan_burnt"] = self.pan_doneness >= pan_recipe["burn_at"]
                if self.pan_temp > recipe["curdle_temp"]:
                    bowl["curdled"] = True
                if bowl["plated_finish"]:
                    bowl["finish_soggy"] = True
                bowl["layers"].append(self.pan_item)
                self.last_note = (
                    f"Plated {self.pan_item} onto Bowl {self.active_bowl + 1}."
                )
                self.pan_item = None
                self.pan_for_bowl = None
                self.pan_doneness = 0
                self.pan_temp = RESIDUAL_PAN_TEMP
        elif move == "prep_fresh":
            self._passive_pan_tick()
            bowl["fresh_prepped"] = True
            self.last_note = (
                f"Prepped {recipe['fresh']} for Bowl {self.active_bowl + 1}."
            )
        elif move == "plate_fresh":
            self._passive_pan_tick()
            if not bowl["fresh_prepped"]:
                self.last_note = f"Prep {recipe['fresh']} before plating Bowl {self.active_bowl + 1}."
            elif bowl["base"] is None:
                self.last_note = (
                    f"Scoop cottage cheese into Bowl {self.active_bowl + 1} first."
                )
            else:
                bowl["plated_fresh"] = True
                if bowl["plated_finish"]:
                    bowl["finish_soggy"] = True
                bowl["layers"].append(recipe["fresh"])
                self.last_note = (
                    f"Added {recipe['fresh']} to Bowl {self.active_bowl + 1}."
                )
        elif move == "add_finish":
            self._passive_pan_tick()
            if bowl["base"] is None:
                self.last_note = (
                    f"Scoop cottage cheese into Bowl {self.active_bowl + 1} first."
                )
            else:
                bowl["plated_finish"] = True
                if bowl["plated_pan"] is None or not bowl["plated_fresh"]:
                    bowl["finish_soggy"] = True
                bowl["layers"].append(recipe["finish"])
                self.last_note = (
                    f"Finished Bowl {self.active_bowl + 1} with {recipe['finish']}."
                )
        elif move == "serve":
            ok, reason = self._grade()
            reward = 1.0 if ok else 0.0
            terminated = True
            self.done = True
            self.last_note = f"Served: {reason}."

        if not terminated and self.steps >= LIMIT:
            truncated = True
            self.done = True
            reason = f"out of time after {LIMIT} steps"
            self.last_note = f"Time up: {reason}."

        info = {
            "move": move,
            "steps": self.steps,
            "reason": reason,
            "success": reward > 0,
            "active_bowl": self.active_bowl,
        }
        return self._frame(), reward, terminated, truncated, info


def _plan_bowl(env: CottageBowl, idx: int) -> list[str]:
    """Build an optimal interleaved move list for one bowl."""
    recipe = env.recipes[idx]
    bowl = env.bowls[idx]
    moves: list[str] = []
    if env.active_bowl != idx:
        moves.append("switch_bowl")

    scoop = "scoop_creamy" if recipe["base"] == "creamy" else "scoop_lean"
    pan_load = "pan_item_1" if idx == 0 else "pan_item_2"

    if recipe["sear_style"] == "gentle sear":
        # 2x heat_med -> 70C, doneness 4 (no cooling step needed!)
        moves.append(scoop)
        if bowl["watery"]:
            moves.append("drain_bowl")
        moves.extend([pan_load, "heat_med", "heat_med", "plate_pan"])
        moves.extend(["prep_fresh", "plate_fresh", "add_finish"])
    else:
        # Hard sear: heat_high (60C, 3) + heat_med (84C, 5), then interleave prep_fresh
        # so passive cooling brings pan to 68C AND carryover takes doneness 5 -> 6!
        moves.append(scoop)
        if bowl["watery"]:
            moves.append("drain_bowl")
        moves.extend([pan_load, "heat_high", "heat_med", "prep_fresh", "plate_pan"])
        moves.extend(["plate_fresh", "add_finish"])

    return moves


def solve(env: CottageBowl) -> list[str]:
    """Deterministic interleaved reference policy for a reset CottageBowl episode."""
    plan: list[str] = []
    for idx in (0, 1):
        sub = _plan_bowl(env, idx)
        for m in sub:
            env.step(MOVES.index(m))
            plan.append(m)
    env.step(MOVES.index("serve"))
    plan.append("serve")
    return plan
