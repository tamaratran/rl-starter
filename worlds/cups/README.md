# Cups

Follow the ball while two hands slide cups around a table. The scene is 3D: the cups, ball, wooden table and the dealer's arms are ray-traced with shadows and seen from a seat at the table, so far cups look smaller and near ones hide them. The observation is a short video of 480x300 frames: one of five red cups is lifted to show a yellow ball, put back, and then the hands swap cups twelve times, three frames per slide. A frame never catches a slide at rest. The agent submits the place (0 at the left) where the cup with the ball ends up.

![A cup is lifted to show the ball, the hands slide the cups, and the right cup is lifted](preview.gif)

What makes it harder than [Shuffle](../shuffle/), which stays in the repo:

- **Hands and arms cover cups.** Each sliding cup is gripped by a hand on an arm reaching in from the near edge, which hides the top of that cup and whatever rests behind the arm.
- **Cups pass in front of each other.** In a swap one cup comes toward you and the other goes away, so the near one hides the far one and the resting cups they cross.
- **Feints.** One slide in five (one feint for every four swaps) pulls a cup out and puts it back where it was.

Every cup looks the same, so the last frame alone gives a one-in-five guess.

```python
env = gym.make("Whim/Cups-v0")
video, info = env.reset(seed=1)  # (51, 300, 480, 3) uint8 frames at 10 per second
*_, verdict = env.step(place)  # {"success", "reason", "picked", "place"}
```

`gym.make("Whim/Cups-v0", cups=3, swaps=6, pace=4)` changes the number of cups (2 to 5), the number of swaps, and the frames each slide takes (1 to 6; fewer is faster). `env.render()` after the answer shows the picked cup lifted, and the ball's cup too if that is another one. `worlds.cups.replay(seed, place)` grades a saved answer on a fresh table.

Film a model's saved tricks, or redraw the preview:

```sh
uv run --frozen --extra players python -m worlds.cups.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
uv run --frozen --extra players python -m worlds.cups.film --preview worlds/cups/preview.gif
```
