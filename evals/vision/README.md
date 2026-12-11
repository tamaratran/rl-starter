# Live vision-agent results

Claude Sonnet 4.6 made one headless attempt per environment at seed 320731, with the replacement Pyraminx tested at seed 200000. It won four of nine. Each task started with a fresh context and allowed up to 64 model calls, subject to its simulator's own limits. One start per task is a smoke test. It gives no estimate of success across seeds.

| Environment and executed actions | Result | What happened |
|---|---:|---|
| [Grocery](grocery.json) · 1 | 1/1 | Named lanes 2 and 4, then joined lane 4 with the one-minute wait. |
| [Hotel](hotel.json) · 6 | 1/1 | Packed all four complimentary items on the pantry-included rate and left the towel and hair dryer. |
| [Shop](shop.json) · 3 | 1/1 | Selected the second kettle, ordered it and finished. It was the cheapest that met the deadline. |
| [Marble](marble.json) · 5 | 1/1 | Started within the target and held level for five ticks. |
| [Dockyard](dockyard.json) · 27 | 0/1 | Hit the back wall during the straight approach. |
| [Cameraman](cameraman.json) · 6 | 0/1 | Previewed four framings, then used the same settings for every cut. The verifier rejected the framing. |
| [Concert](concert.json) · 5 | 0/1 | Hurried upward five times and knocked someone down on the fifth move. |
| [Pyraminx](pyraminx.json) · 10 | 0/1 | Used all ten layer twists without solving the three-twist scramble. |
| [Spacewalk](spacewalk.json) · 32 | 0/1 | Exhausted its oxygen before repairing the panel. |

On a [supplemental Marble attempt](marble-offset.json) at seed 320732, the marble started at −0.660 with the target at +0.263. The agent reached −0.074 at the 64-call limit. The simulator replay graded the unfinished trajectory 0/1. The table counts only the first attempt in each environment.

The earlier [Pocket Cube attempt](pocket-cube.json) remains replayable under its original environment ID.

## Repeat the test

From the repository root, set `ANTHROPIC_API_KEY` and run the first command for fresh model decisions. The second command renders and grades existing actions offline. The replay CLI exits with status 1 for a losing episode and still saves its video and verdict.

```sh
uv run --frozen --extra vision --extra players python -m worlds.vision_eval --output live-runs
uv run --frozen --extra players python -m worlds.headless --replay evals/vision/spacewalk.json --output flight
```

The agent gets the task text, its own previous controls and short notes, and the current image. For Shop and Marble the image is drawn solely from the Gymnasium observation. Cameraman also permits viewfinder previews. The harness records the model's tool calls, then replays the executed actions in a fresh simulator to assign a score. The live run saves initial and final PNGs. Model decisions may vary on another run of the same seed.
