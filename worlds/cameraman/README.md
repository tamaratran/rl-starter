# Cameraman

Film the lead dancer through the six cuts in the [original video](https://x.com/jarvis_best/status/2129210828679512226). **Watch matched take** plays the original alongside a scripted reconstruction. To film your own, adjust pan, tilt and zoom, then choose **Record shot** six times. The player encodes your actions as a downloadable silent MP4.

[Open the standalone player](https://cameraman-studio--9cjxt41f.preview.devinapps.com/)

![Cameraman episode replay](preview.gif)

Launch from this folder with `uv` and open http://127.0.0.1:8173/.

```sh
uv run --frozen --extra players uvicorn worlds.cameraman.server:app --port 8173
```

## Scene and score

The source is a 19.3-second portrait clip with six lead performers. The simulation samples it at 8 fps. Each of the 155 frames has 13 lead-dancer landmarks (nose, shoulders, elbows, wrists, hips, knees and ankles), measured offline using MediaPipe Pose. Frame 99 uses linear interpolation between adjacent detections. The office, wardrobe and cast are a 3D scene: round-limbed figures ray-traced under a light, standing on one line across a room with a window wall, desks and a carpet, seen through a perspective lens. Background dancers loop their own measured movement while the lead performs the corresponding shot.

Each cut has a stage mark and a scale calibrated from the lead's median torso size in the source. These map the recorded movement onto the stage. A camera action slides the camera sideways, raises or lowers it, and sets the zoom, so the wall behind the dancers shifts against them as the camera moves. The reconstructed pose moves throughout the shot. The operator can rehearse the framing before committing it.

For each frame the verifier projects the lead's 13 joints through the submitted camera and compares them to the same joints in the original. It averages the Euclidean distances in pixels and divides by the frame diagonal. A completed take earns 1 when **every** frame is within 4.5%. The reported worst and mean errors show how far the framing drifted. The score measures composition and timing at fixed cuts. Clothing, background texture, sound and pixel equality are outside the metric.

## Measured camera (`Whim/Cameraman-v2`)

`Whim/Cameraman-v1` (`moving.py`) films each cut with seven camera settings the camera glides between, but takes every change in the lead's place and size in the picture for camera movement and stands her on one spot. `Whim/Cameraman-v2` (`tracked.py`) measures the real camera from the office behind the dancers: `track.py` follows background points from frame to frame and writes each frame's shift and scale to `background.json`. The camera's aim and zoom follow that; what is left of the lead's change in size is her walking towards or away from the lens, so the dancers move about the room and the office holds still unless the camera moves. The score is the mean over frames of how close the 13 projected joints are to the original, 0 at 10% of the frame diagonal. The real camera sampled at the seven moments scores about 94%.

## Circle around the tripod (`agent.py`, `circle.py`)

The agent task and the site stage the dance as it was filmed: the six dancers stand in a circle around the camera, which sits on a tripod in the middle of the office and only turns, tips and zooms. `pan` and `tilt` are degrees (pan -60 to 360, about 60 between dancers; tilt -35 to 35) and zoom is 0.5 to 2. `circle.staged()` turns the measured camera of `tracked.py` into those angles and puts each tracked joint on its line of sight from the lens, in an upright plane far enough off for the dancer's feet to reach the carpet. The page's renderer poses a skinned figure on those joints frame by frame, leaning her in over the lens when her torso looks short. The score is unchanged: the mean over frames of how close the 13 joints, seen through the submitted camera, are to the original, 0 at 10% of the frame diagonal. The measured camera scores 100%.

## Agent interface

`gym.make("Whim/Cameraman-v0")` returns paired RGB frames after importing `worlds`. The Box action is `[pan, tilt, zoom]`. The MCP adapter exposes `observe`, `reference(shot)`, `viewfinder(pan, tilt, zoom)`, and `record(pan, tilt, zoom)`. The separate practice runner freezes and replays the six recorded camera settings to grade an agent. The held-out setup reverses the cast's stage marks.

The [model benchmark](../../evals/bench/) films through a viewfinder with every tool off: on each cut the model is shown the original frame beside its camera view, may try up to eight settings and see each result, then records.

From the repository root with Claude Code and an Anthropic key:

```sh
uv run --extra agent-eval python -m worlds.practice --plan evals/cameraman/practice.json --model claude-sonnet-4-6 --output-dir camera-practice
```

## Reward-trained policy

The preview shows a frozen policy that learned pan, tilt and zoom from per-cut framing penalties and the terminal bonus. Training and evaluation use the same six cuts and two named stage layouts. [Training code](train.py) · [Results on fresh seeds](report.json)

```sh
uv run --frozen --extra players python -m worlds.headless --env cameraman --output wins
```
