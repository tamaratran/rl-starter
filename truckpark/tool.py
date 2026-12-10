from base64 import b64encode
from io import BytesIO

from PIL import Image

DRIVE_TOOL = {
    "type": "function",
    "name": "drive",
    "description": "Advance the truck and return a new top-down image. Front wheels turn left at positive steering. Positive speed moves forward, negative reverses, zero brakes and holds. Speed and steering change gradually.",
    "parameters": {
        "type": "object",
        "properties": {
            "steer_deg": {"type": "number", "minimum": -32, "maximum": 32},
            "speed_mps": {"type": "number", "minimum": -2, "maximum": 2},
            "seconds": {"type": "number", "minimum": 0.2, "maximum": 2},
        },
        "required": ["steer_deg", "speed_mps", "seconds"],
        "additionalProperties": False,
    },
}
GOAL = (
    "Back the white trailer with the orange tractor into the green receiving bay. "
    "Align the trailer's rear edge with the dark green REAR STOP line, center it in the bay, "
    "then brake and hold still for one second. Avoid all contact. Use only the top-down images and drive tool. "
    "The scale bar is five metres. You may pull forward to correct."
)


def image_url(frame):
    buf = BytesIO()
    Image.fromarray(frame).save(buf, format="PNG", compress_level=2)
    return "data:image/png;base64," + b64encode(buf.getvalue()).decode("ascii")


def drive(env, *, steer_deg, speed_mps, seconds):
    return env.step([steer_deg, speed_mps, seconds])
