# EyeRead

Tell which page of a book someone is reading by watching their eyes. The observation is a webcam clip of 640x360 frames at three per second, 20 to 30 seconds long: a reader's face and the cover of the book they hold, never the page. With it come pictures of six consecutive pages of that book. The agent submits which of them was read.

![A reader's eyes sweep the lines of a hidden page, then the page is shown with the fixations drawn on it](preview.gif)

The idea is from [a demo by Srijit Iyer](https://x.com/srijitiyer/status/2133985648436715909), where a model named the page from a 55-second webcam recording.

What is modelled:

- **The book.** The pages are *Pride and Prejudice* (public domain, in `book.txt`), set justified in a serif face with indented paragraphs, short last lines, a running head and page numbers. The candidates are consecutive pages, so only where their paragraphs break tells them apart.
- **The reading.** Fixations follow reading research: one a little left of the middle of most words for about a quarter of a second, longer on long words and at the end of a sentence; short words are often skipped and long ones looked at twice; about one move in nine goes back; the sweep to a new line often lands short and is corrected.
- **The reader.** They glance at the camera, read the page once and look up. They blink, more often at line ends, and sometimes glance away. The head follows the eyes down the page, so the eyes move far less down than across, and it drifts, tilts and shifts in the chair.
- **The camera.** Each reading has its own face, skin, hair, glasses or none, room, light and book jacket. The picture is slightly soft, vignetted, tinted, grainy and JPEG-compressed, and the exposure drifts. The clip is not mirrored: the reader's left-to-right is right-to-left in the picture.
- **The scale.** An iris moves 6 to 8 pixels from one edge of the column to the other and under 2 pixels from the top line to the bottom.

```python
env = gym.make("Whim/EyeRead-v0")
video, info = env.reset(
    seed=1
)  # (frames, 360, 640, 3) uint8; info["pages"], info["numbers"]
*_, verdict = env.step(candidate)  # {"success", "reason", "picked", "page"}
```

`gym.make("Whim/EyeRead-v0", pages=10, lines=16, pace=0.2, zoom=1.6)` changes the number of candidate pages (2 to 12), the lines on a page (8 to 16), the seconds per fixation (0.18 to 0.4) and how close the camera is, in pixels per millimetre (1.2 to 2.4). `worlds.eyeread.VARIANTS` names the three settings the benchmark uses. `env.render()` after the answer shows the named page beside the page read, with the fixations drawn on it. `worlds.eyeread.replay(seed, candidate)` grades a saved answer on a fresh reading. A reset renders the whole clip and takes about ten seconds.

`worlds.eyeread.solver.follow(video, pages)` is a reference watcher that uses the pictures alone. It finds the irises as two dark discs, places the head by the eyebrows, and takes how far the irises sit to one side in each frame. It reads each candidate's line ends from its picture, counts the sweeps back to the left, and names the page whose lines fit the path best. Across seeds 0 to 39 it names 35 of 40 pages among four, 32 of 40 among six and 33 of 40 among ten; the rest are pages too alike for one reading to separate.

Film a model's saved readings, or redraw the preview:

```sh
uv run --frozen --extra players python -m worlds.eyeread.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
uv run --frozen --extra players python -m worlds.eyeread.film --preview worlds/eyeread/preview.gif
```
