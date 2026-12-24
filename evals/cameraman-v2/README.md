# Cameraman against the measured camera

`Whim/Cameraman-v2` (`worlds/cameraman/tracked.py`) grades a camera path against the real
camera, measured from the office behind the dancers, and lets the dancers walk towards and away
from it. `Whim/Cameraman-v1` took all of the lead dancer's movement in the picture for camera
movement.

These rows are not new model runs. They are the camera paths saved in `evals/cameraman-v1/`,
graded again:

```
uv run --frozen --all-extras python -m worlds.cameraman.regrade
```

Each model chose its settings while looking at the v1 picture, so a fresh run on v2 may score
differently. `regraded_from` on each row holds the v1 score.
