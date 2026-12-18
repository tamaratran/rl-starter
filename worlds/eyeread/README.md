# EyeRead

Tell which page of a book someone is reading by watching their eyes. The observation is a webcam clip of 480x300 frames at three per second: a reader's face and the cover of the book they hold, never the page. With it come pictures of six consecutive pages of that book. The agent submits which of them was read.

![A reader's eyes sweep the lines of a hidden page, then the page is shown with the gaze drawn on it](preview.gif)

The idea is from [a demo by Srijit Iyer](https://x.com/srijitiyer/status/2133985648436715909), where a model named the page from a 55-second webcam recording.

What the eyes give away, and what gets in the way:

- **Each line is a sweep.** The eyes move along a line in fixations of about a quarter of a second, then jump back for the next line. Short last lines of paragraphs, indented first lines, ragged line ends and section breaks give each page its own pattern.
- **Reading is uneven.** Fixations vary in length, words are skipped, and one move in ten goes back along the line to re-read.
- **The picture is small and unsteady.** An iris moves 13 pixels from the middle of the page to its edge and 5 pixels from the middle to the top, the head drifts a few pixels, the gaze jitters, and blinks hide some frames.
- **The clip is not mirrored.** The reader's left-to-right is right-to-left in the picture.
- **The pages are from one book.** Same type, same column and the same number of lines, so only the layout tells them apart.

```python
env = gym.make("Whim/EyeRead-v0")
video, info = env.reset(seed=1)  # (frames, 300, 480, 3) uint8; info["pages"], info["numbers"]
*_, verdict = env.step(candidate)  # {"success", "reason", "picked", "page"}
```

`gym.make("Whim/EyeRead-v0", pages=10, lines=12, pace=0.2, noise=0.026, blink=0.06)` changes the number of candidate pages (2 to 12), the lines on a page (6 to 16), the seconds per fixation, the gaze jitter as a share of the column, and the chance that a frame is a blink. `worlds.eyeread.VARIANTS` names the three settings the benchmark uses. `env.render()` after the answer shows the named page beside the page read, with the gaze drawn on it. `worlds.eyeread.replay(seed, candidate)` grades a saved answer on a fresh reading.

`worlds.eyeread.solver.follow(video, pages)` is a reference watcher that uses the pictures alone: it finds the pupils under the eyebrows in each frame, reads each candidate's line ends from its picture, and names the page whose lines the gaze path fits best. It names the page in 120 of 120 readings across the three settings.

Film a model's saved readings, or redraw the preview:

```sh
uv run --frozen --extra players python -m worlds.eyeread.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
uv run --frozen --extra players python -m worlds.eyeread.film --preview worlds/eyeread/preview.gif
```
