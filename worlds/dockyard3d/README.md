# Dockyard 3D (Cab & Mirror View)

Reverse an articulated tractor-trailer into Receiving Bay 01 from the **driver's seat**, looking forward through the windshield and backing in using the **left and right side mirrors**.

![Dockyard 3D driver's-seat and mirror parking replay](preview.gif)

## Launch the interactive 3D player

Run from the repository root with `uv` and open http://127.0.0.1:8175/.

```sh
uv run --frozen --extra players uvicorn worlds.dockyard3d.server:app --port 8175
```

- Use **▶ Play reference** to watch the reference driver back an angled trailer into Bay 01 using the mirrors.
- Drive manually with the sliders or keyboard (`A`/`D` or `←`/`→` to steer, `W`/`S` or `↑`/`↓` for speed, `Space` to brake, `Enter` to send a drive call, `Q`/`E` or mouse drag on the windshield to glance left/right).
- Toggle **View: 3D Live / Gym Obs** to compare the 60fps browser 3D cab view against the exact Python `Whim/Dockyard3D-v0` RGB observation.

## Use with Gymnasium

`Whim/Dockyard3D-v0` reuses the exact tractor-trailer kinematics, yard geometry, scenarios (`straight`, `angle`, `pullup`), action space, and deterministic parking verifier from `truckpark/` (`Whim/Dockyard-v0`), replacing the top-down view with a `640×360` first-person cab + side-mirror RGB observation:

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Dockyard3D-v0")
obs, info = env.reset(seed=42, options={"case": "angle"})
obs, reward, terminated, truncated, info = env.step([16, -1.7, 2.0])
```

- **Windshield view**: Driver's-seat perspective over the orange tractor hood into the yard, with a rotating steering wheel and digital dash telemetry (`R/N/D`, speed, steering angle, elapsed time).
- **Side mirrors**: Horizontally mirrored Left & Right West-Coast mirrors (`L MIRROR`, `R MIRROR`) plus wide-angle convex blind-spot spotters (`WIDE L`, `WIDE R`) showing the articulated white trailer, amber rear marker strips, yellow/black bay doorposts, green bay lines, and vertical/floor `REAR STOP` markers.
