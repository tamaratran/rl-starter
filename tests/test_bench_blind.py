import json
import subprocess
import sys

ECHO = "import json,sys; r=json.load(sys.stdin); print(json.dumps({'n': len(r['images']), 'image': r['image'], 'prompt': r['prompt']}))"


def test_blind_takes_the_pictures_away_and_keeps_the_rest():
    request = {
        "prompt": "p",
        "image": "a.png",
        "images": ["a.png", "b.png"],
        "schema": {},
    }
    done = subprocess.run(
        [sys.executable, "-m", "worlds.bench.blind", sys.executable, "-c", ECHO],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(done.stdout) == {"n": 0, "image": None, "prompt": "p"}
