"""Answer one benchmark request with its pictures taken away: the no-pictures baseline.

Wrap any `command:` harness with it:

python -m worlds.bench.extra "command:python -m worlds.bench.blind python -m worlds.bench.codex gpt-6.3-astra" --env poker --no-cache --output evals/blind

An environment that is about its pictures should score at chance here. One that does not is
answerable from its prompt alone, and its score with pictures proves nothing about seeing.
"""

import json
import subprocess
import sys


def main():
    request = json.load(sys.stdin)
    request["images"], request["image"] = [], None
    done = subprocess.run(
        sys.argv[1:],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        check=False,
    )
    sys.stderr.write(done.stderr)
    sys.stdout.write(done.stdout)
    sys.exit(done.returncode)


if __name__ == "__main__":
    main()
