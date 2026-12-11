# Grocery checkout

Read your basket and the five checkout signs. Select every eligible lane and join the one with the shortest posted wait. Try either basket yourself or replay Claude’s decision.

[Open the standalone player](https://grocery-checkout--6sha9pv3.preview.devinapps.com/)

![Grocery checkout episode replay](preview.gif)

Launch from this folder with `uv` and open http://127.0.0.1:8172/.

```sh
uv run --frozen --extra players uvicorn worlds.grocery.server:app --port 8172
```

## Reward-trained policy

The preview shows a contextual bandit that learned which sign types to select and which wait rank to join. Each checkout supplies one terminal reward. [Training code](train.py) · [Results on fresh seeds](report.json)

```sh
uv run --frozen --extra players python -m worlds.headless --env grocery --output wins
```
