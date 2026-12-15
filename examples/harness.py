"""A minimal harness for `worlds.bench.run "command:python examples/harness.py"`.

It reads one JSON request on stdin: `prompt`, `image` (a PNG path), `schema` (the JSON
Schema of the plan) and `max_tokens`. It must print the plan as one JSON object on the
last line of stdout. Replace `think` with your own agent loop, CLI or local model.
"""

import json
import sys


def think(prompt, image, schema):
    """Return a plan matching `schema`. This placeholder submits an empty plan."""
    return {
        name: [] if rule.get("type") == "array" else ""
        for name, rule in schema["properties"].items()
    }


if __name__ == "__main__":
    request = json.load(sys.stdin)
    print(json.dumps(think(request["prompt"], request["image"], request["schema"])))
