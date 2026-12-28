# Dockyard 3D (Cab & Mirror View)

Reverse an articulated tractor-trailer into Receiving Bay 01 from the **driver's seat**, looking forward through the windshield and backing in using the **left and right side mirrors**.

![Dockyard 3D driver's-seat and mirror parking replay](preview.gif)

## Launch the interactive 3D player

Run from the repository root with `uv` and open http://127.0.0.1:8175/.

```sh
uv run --frozen --extra players uvicorn worlds.dockyard3d.server:app --port 8175
```

- Select **Angled approach** and **▶ Play reference** to watch the driver back into Bay 01 using the mirrors.
- Drive manually with the sliders or keyboard (`A`/`D` or `←`/`→` to steer, `W`/`S` or `↑`/`↓` for speed, `Space` to brake, `Enter` to send a drive call, `Q`/`E` or mouse drag on the windshield to glance left/right).
- Toggle **View: 3D Live / Gym Obs** to compare the WebGL 2 view against the exact Python `Whim/Dockyard3D-v0` RGB observation. Browsers without WebGL 2 show the Gym view after each drive call.

## Use with Gymnasium

`Whim/Dockyard3D-v0` reuses the exact tractor-trailer kinematics, yard geometry, scenarios (`straight`, `angle`, `pullup`), action space, and deterministic parking verifier from `truckpark/` (`Whim/Dockyard-v0`), replacing the top-down view with a `640×360` first-person cab + side-mirror RGB observation:

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Dockyard3D-v0")
obs, info = env.reset(seed=42, options={"case": "angle"})
obs, reward, terminated, truncated, info = env.step([16, -1.7, 2.0])
```

- **Windshield view**: Look over the hood toward the yard. The wheel, steering gauge, speedometer and digital dash respond to the simulated vehicle.
- **Side mirrors**: Use the upper mirrors to line up the trailer with the striped posts. The lower wide-angle mirrors show nearby obstacles as the cab swings. Stop when the trailer's rear corners reach the white stripe across the green guides.

Both renderers project the same textured 3D surfaces through five cameras defined in `scene.py`. The four rear-facing views are flipped horizontally. The cab artwork frames the views; the trailer, markings, shadows and obstacles move with the simulated pose. Generated artwork and prepared WebP textures ship locally under `web/`. Gym uses Pillow and NumPy without a browser or GPU.

## Busy yard

`gym.make("Whim/Dockyard3D-v0", **worlds.dockyard3d.LARGE)` is the same bay at the end of a yard 30 m longer (88 by 32 m), with eight parked trailers instead of one. Two of them stand either side of the lane into the bay, 8.2 m apart. Each drive starts 20 m further from the bay than in the plain yard, after the same approach, so the reference drive is five two-second reverses longer and still parks in all nine drives. The truck, the bay, the 90 seconds and the verdicts are unchanged; touching a new trailer ends the drive as `contact: parked trailer N`.

The benchmark runs it as the `<case>, busy yard` variants with up to 48 commands. Saved drives carry `size`, which the film uses to rebuild the yard and to write `<case>-<seed>-large.mp4`. The browser player still shows the plain yard only. [Larger benchmark results](../../evals/larger/README.md)
