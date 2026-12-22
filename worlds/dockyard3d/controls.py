"""Explicit driving controls (gear, steering, gas, brake, duration) for Dockyard 3D."""

from collections.abc import Mapping

MAX_SPEED = 2.0

CONTROLS_TOOL = {
    "type": "function",
    "name": "drive",
    "description": (
        "Operate the truck controls and return the new cab view. "
        "Set gear ('R' reverse or 'D' drive), steer_deg (-32 right to +32 left), "
        "gas (0 to 1), brake (0 to 1), and seconds (0.2 to 2.0). "
        "Speed and steering change gradually."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "gear": {"type": "string", "enum": ["R", "D"]},
            "steer_deg": {"type": "number", "minimum": -32, "maximum": 32},
            "gas": {"type": "number", "minimum": 0, "maximum": 1},
            "brake": {"type": "number", "minimum": 0, "maximum": 1},
            "seconds": {"type": "number", "minimum": 0.2, "maximum": 2},
        },
        "required": ["gear", "steer_deg", "gas", "brake", "seconds"],
        "additionalProperties": False,
    },
}


def validate_controls(controls: Mapping) -> dict:
    """Validate an explicit control dict and return normalized values."""
    gear = controls.get("gear")
    if gear not in ("R", "D"):
        raise ValueError("Gear must be 'R' or 'D'")
    values = {}
    limits = {
        "steer_deg": (-32.0, 32.0),
        "gas": (0.0, 1.0),
        "brake": (0.0, 1.0),
        "seconds": (0.2, 2.0),
    }
    for key, (lo, hi) in limits.items():
        val = controls.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(f"Missing or non-numeric control: {key}")
        fval = float(val)
        if not (lo <= fval <= hi):
            raise ValueError(f"Control {key}={fval} outside [{lo}, {hi}]")
        values[key] = fval
    return {"gear": gear, **values}


def controls_to_drive(controls: Mapping) -> list[float]:
    """Convert explicit gear/steer/gas/brake/seconds controls to [steer_deg, speed_mps, seconds]."""
    c = validate_controls(controls)
    net = max(0.0, c["gas"] - c["brake"])
    sign = -1.0 if c["gear"] == "R" else 1.0
    speed_mps = sign * net * MAX_SPEED if net > 0 else 0.0
    return [c["steer_deg"], speed_mps, c["seconds"]]


def drive_to_controls(action, default_gear: str = "R") -> dict:
    """Normalize either a control dict or legacy [steer_deg, speed_mps, seconds] into a control dict."""
    if isinstance(action, Mapping):
        if "gear" in action or "gas" in action or "brake" in action:
            return validate_controls(action)
        steer_deg = float(action["steer_deg"])
        speed_mps = float(action["speed_mps"])
        seconds = float(action["seconds"])
    else:
        steer_deg, speed_mps, seconds = (float(v) for v in action)
    if abs(speed_mps) < 1e-6:
        return {
            "gear": default_gear if default_gear in ("R", "D") else "R",
            "steer_deg": steer_deg,
            "gas": 0.0,
            "brake": 1.0,
            "seconds": seconds,
        }
    gear = "R" if speed_mps < 0 else "D"
    gas = min(1.0, abs(speed_mps) / MAX_SPEED)
    return {
        "gear": gear,
        "steer_deg": steer_deg,
        "gas": gas,
        "brake": 0.0,
        "seconds": seconds,
    }


def describe_controls(controls: Mapping) -> str:
    """Plain-English summary of the active driving action for video banners."""
    gear = controls.get("gear", "R")
    steer = float(controls.get("steer_deg", 0.0))
    gas = float(controls.get("gas", 0.0))
    brake = float(controls.get("brake", 0.0))

    parts = []
    if brake > 0.05 and brake >= gas:
        parts.append(f"Brake {round(brake * 100)}%")
    else:
        parts.append("Reverse" if gear == "R" else "Drive")
        if abs(steer) >= 1.0:
            side = "Left" if steer > 0 else "Right"
            parts.append(f"Steer {side} {abs(steer):.0f}°")
        if gas > 0.05:
            parts.append(f"Gas {round(gas * 100)}%")
        if brake > 0.05:
            parts.append(f"Brake {round(brake * 100)}%")
    if brake > 0.05 and brake >= gas and abs(steer) >= 1.0:
        side = "Left" if steer > 0 else "Right"
        parts.insert(0, f"Steer {side} {abs(steer):.0f}°")
    return "  +  ".join(parts)
