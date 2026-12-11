# Marble

Tilt a one-dimensional track until the marble settles on the target. The preview shows a three-weight controller learned by testing candidate policies against the simulator’s parking reward.

![Trained Marble episode](preview.gif)

Generate the graded video and action log from this folder.

```sh
uv run --frozen --extra players python -m worlds.headless --env marble --output wins
```

[Training code](train.py) · [Results on fresh seeds](report.json)
