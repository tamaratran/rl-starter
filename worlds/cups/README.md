# Cups

Follow the ball while two hands slide cups around a table. The scene is 3D: the cups, ball, wooden table and the dealer's arms are ray-traced with shadows and seen from a seat at the table, so far cups look smaller and near ones hide them. The observation is a short video of 560x300 frames: one of seven red cups is lifted to show a yellow ball, put back, and then the hands move cups 24 times, two frames per slide. A frame never catches a slide at rest. The agent submits the place (0 at the left) where the cup with the ball ends up.

![A cup is lifted to show the ball, the hands slide the cups, and the right cup is lifted](preview.gif)

What makes it harder than [Shuffle](../shuffle/), which stays in the repo:

- **Hands and arms cover cups.** Each sliding cup is gripped by a hand on an arm reaching in from the near edge, which hides the top of that cup and whatever rests behind the arm.
- **Cups pass in front of each other.** In a swap one cup comes toward you and the other goes away, so the near one hides the far one and the resting cups they cross.
- **Double swaps and rotations.** Two pairs of cups can swap at once with four hands on the table, and three cups can rotate through each other's places in one move.
- **Feints and fake-outs.** For every four moves there is one that changes nothing: a cup is pulled out and put back, or two cups lunge toward each other and return to their own places.

Every cup looks the same, so the last frame alone gives a one-in-five guess.

```python
env = gym.make("Whim/Cups-v0")
video, info = env.reset(seed=1)  # (66, 300, 560, 3) uint8 frames at 10 per second
*_, verdict = env.step(place)  # {"success", "reason", "picked", "place"}
```

`gym.make("Whim/Cups-v0", cups=3, swaps=6, pace=4)` changes the number of cups (2 to 7), the number of swaps, and the frames each slide takes (1 to 6; fewer is faster). `env.render()` after the answer shows the picked cup lifted, and the ball's cup too if that is another one. `worlds.cups.replay(seed, place)` grades a saved answer on a fresh table.

Film a model's saved tricks, or redraw the preview:

```sh
uv run --frozen --extra players python -m worlds.cups.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
uv run --frozen --extra players python -m worlds.cups.film --preview worlds/cups/preview.gif
```
