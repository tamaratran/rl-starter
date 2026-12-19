"""A minimal harness for `python -m worlds.bench "command:python examples/harness.py"`.

It reads one JSON request on stdin:
  - `prompt`: task instructions
  - `image`: path to the first PNG (or None for text-only environments like maze)
  - `images`: list of all PNG paths in order (empty for text-only environments)
  - `schema`: JSON Schema of the expected plan
  - `max_tokens`: reply token budget

Print the plan as one JSON object on the last line of stdout.
Optional: include `"_usage": {"input_tokens": ..., "output_tokens": ...}` to report token counts.
Replace `think` with your own agent loop, CLI or local model.
"""

import json
import sys


def think(prompt, images, schema):
    """Return a plan matching `schema`. This placeholder submits an empty plan."""
    defaults = {
        "array": [],
        "string": "",
        "integer": 0,
        "number": 0.0,
        "boolean": False,
    }
    return {
        name: defaults.get(rule.get("type"), "")
        for name, rule in schema.get("properties", {}).items()
    }


if __name__ == "__main__":
    request = json.load(sys.stdin)
    images = request.get("images") or (
        [request["image"]] if request.get("image") else []
    )
    print(json.dumps(think(request["prompt"], images, request["schema"])))
