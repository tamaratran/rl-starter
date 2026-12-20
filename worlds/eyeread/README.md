# EyeRead

Tell which page of a book someone is reading by watching their eyes. The observation is a real webcam clip of 72 frames at 640x360, sped up four times: a reader's face and the edge of the book they hold, never the page. With it come pictures of six consecutive pages of that book. The agent submits which of them was read.

![A reader's eyes sweep the lines of a hidden page, then the page named is shown beside the page read](preview.gif)

The clip is from [a demo by Srijit Iyer](https://x.com/srijitiyer/status/2133985648436715909), who recorded himself reading one page of *Quantum Computing Since Democritus* and had a model name it. The frames are stored as one sheet in `real/srijit.jpg`; the candidate pages, with the book's own line breaks and paragraph indents, and the page he read are in `real/srijit_pages.json`.

```python
env = gym.make("Whim/EyeRead-v0")
video, info = env.reset(
    seed=0
)  # (72, 360, 640, 3) uint8; info["pages"], info["numbers"]
*_, verdict = env.step(candidate)  # {"success", "reason", "picked", "page"}
```

`gym.make("Whim/EyeRead-v0", pages=4)` shows fewer candidates (2 to 6); the seed picks which run of consecutive pages, always holding the one read. `env.render()` after the answer shows the named page beside the page read. `worlds.eyeread.replay(seed, candidate)` grades a saved answer.

Limits: there is one clip, so the benchmark has a single round and the answer is the same every time; a score here is one hit or miss, not a rate. No reference reader has shown the page can be told from these frames. An earlier version drew a cartoon reader over *Pride and Prejudice*; it was removed in favour of the real clip, along with its saved runs.

Film a model's saved reading, or redraw the preview:

```sh
uv run --frozen --extra players python -m worlds.eyeread.film evals/codex/command-codex-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
uv run --frozen --extra players python -m worlds.eyeread.film --preview worlds/eyeread/preview.gif
```
