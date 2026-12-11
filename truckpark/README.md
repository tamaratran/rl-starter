# Dockyard

Reverse a tractor-trailer into the receiving bay. Play a recorded drive or open **Controls** to steer it yourself.

[Open the standalone player](https://dockyard-parking--0wt1w7fm.preview.devinapps.com/)

![Dockyard episode replay](preview.gif)

Launch from this folder with `uv` and open http://127.0.0.1:8171/.

```sh
uv run --frozen --extra players uvicorn truckpark.server:app --port 8171
```

## Train the straight-approach policy

```sh
uv run --frozen --extra dockyard python -m truckpark.train --output dockyard-run
```

The agent observes the rear hinges in the camera image and remembers its previous throttle setting. It explores three actions with steering fixed at zero: reverse, creep and brake. Each episode feeds its transitions into a backward Q-learning sweep. The only positive reward comes from the existing parking verifier. The runner saves a NumPy Q-table, training counts and a held-out action trace that can be regraded with `python -m truckpark.grade`.

With seed 7 and 350 training starts, it went from **2/48 to 48/48** straight parks on the same unseen test seeds. All 48 angled tests jackknifed. In the standalone player, choose **Straight approach → Controls → Q-learning (straight)** to replay the first test drive.
