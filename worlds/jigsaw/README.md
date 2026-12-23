# Jigsaw

A jigsaw puzzle lies scattered on a screen, and the agent puts it together with a mouse. There is no picture on the box: the only view of the picture is the pieces themselves.

![A 60-piece puzzle at the start](preview.png)

The observation is a 1280x800 screenshot of the table. The action is one drag, `[from_x, from_y, to_x, to_y]` in pixels: the press picks up the topmost piece under it and the piece moves by the distance dragged. A piece dropped within 0.3 of a piece's side of where it belongs beside a neighbour clicks onto it, and joined pieces move as one from then on. Pieces are never turned. A press on bare table moves nothing and still uses a drag.

| Pieces | Grid | Side of a piece | Drags allowed |
|---|---|---|---|
| 24 | 6 x 4 | 108 px | 120 |
| 60 | 10 x 6 | 72 px | 300 |
| 144 | 16 x 9 | 48 px | 720 |

The score is the share of the joins made, `(pieces - parts) / (pieces - 1)`, where `parts` counts the separate joined parts and loose pieces on the table. An untouched table scores 0, every click adds the same amount, and a finished picture scores 1. It is read from where the pieces lie and is paid as the reward when the picture is finished or the drags run out. The verdict also reports `largest`, the number of pieces in the biggest joined part.

```python
env = gym.make("Whim/Jigsaw-v0", pieces=60)
table, info = env.reset(seed=1)
table, reward, finished, out_of_drags, verdict = env.step([412, 300, 640, 388])
```

The seed picks the picture (`harbor`, `market` or `garden`, or pass `picture=`), cuts the tabs and blanks, and scatters the pieces. The three pictures were generated for this environment.

Three more pictures have pieces that look alike: `sky`, `sea` and `tiles`. A seed never draws one, so earlier seeds keep their picture; ask for one with `picture="tiles"` or `--picture tiles`. They were generated for this environment too.

Run a model and save its drags to `evals/jigsaw/`, then film a saved run:

```sh
uv run --frozen --extra bench python -m worlds.jigsaw.play codex:gpt-6.3-astra --pieces 24 --seeds 0 1 2
uv run --frozen --extra bench python -m worlds.jigsaw.film evals/jigsaw/gpt-6.3-astra-24-0.json jigsaw.mp4
```

The runner shows the model the table and takes up to five drags before it looks again, at most twice as many looks as there are pieces. The model keeps only its own notes and what its last drags did.

The idea comes from Anthropic's demonstration of Claude solving a 144-piece jigsaw by computer use.

## Results

Average score over the runs saved in `evals/jigsaw/`, played on the subscriptions with `worlds.jigsaw.play` (three seeds at 24 pieces, two at 60, one at 144).

| Model | 24 pieces | 60 pieces | 144 pieces |
|---|---:|---:|---:|
| `gpt-6.3-astra` | 100% | 100% | 41% |
| `claude-fable-5-2` | 75% | 25% | |
| `gpt-6-astra` | 61% | 23% | |
| `claude-opus-5-5` | 41% | 12% | 7% |
| `claude-sonnet-5-5` | 6% | 3% | |
| `claude-haiku-5-5` | 4% | 0% | |

One 60-piece run each (seed 0) on the pictures whose pieces look alike, next to the two 60-piece runs above:

| Model | `garden`, `market` | `sky` | `sea` | `tiles` |
|---|---:|---:|---:|---:|
| `gpt-6.3-astra` | 100%, 100% | 100% | 100% | 81% |
| `claude-fable-5-2` | 25%, 24% | 68% | 83% | 36% |

Only `tiles` is harder. `sky` and `sea` fade smoothly from light to dark, which tells a model roughly where each piece goes.
