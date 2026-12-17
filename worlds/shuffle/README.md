# Shuffle

Follow one card while the cards on a table swap places quickly. The observation is a short video: one card is shown face up, turned over, and then the five cards swap places twenty times, one or two swaps at once, three frames per swap. The agent submits the place (0 at the left) where that card ends up.

![The cards swap places and the reference watcher's card is turned over](preview.gif)

Every card back looks the same, so the last frame alone gives a one-in-five guess. The answer is only in the motion.

```python
env = gym.make("Whim/Shuffle-v0")
video, info = env.reset(seed=1)  # (63, 180, 320, 3) uint8 frames at 12 per second
*_, verdict = env.step(place)  # {"success", "reason", "picked", "place"}
```

`gym.make("Whim/Shuffle-v0", cards=3, swaps=60, pace=2)` changes the number of cards (2 to 5), the number of swaps, and the frames each swap takes (2 to 6; fewer is faster). `worlds.shuffle.solver.follow(video)` is a reference watcher that reads only the frames. Redraw the preview with:

```sh
uv run --frozen --extra players python -m worlds.shuffle.preview
```
