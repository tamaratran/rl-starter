# Grocery checkout

Read your basket and the five checkout signs. Select every eligible lane and join the one with the shortest posted wait. Try either basket yourself or replay Claude’s decision.

[Open the standalone player](https://grocery-checkout--6sha9pv3.preview.devinapps.com/)

![Grocery checkout episode replay](preview.gif)

Launch from this folder with `uv` and open http://127.0.0.1:8172/.

```sh
uv run --frozen --extra players uvicorn worlds.grocery.server:app --port 8172
```
