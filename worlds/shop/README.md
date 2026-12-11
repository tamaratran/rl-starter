# Shop

Select, quote, order or cancel a kettle. The preview shows the trained Q-learning policy buying the cheapest offer that meets the delivery deadline.

![Trained Shop episode](preview.gif)

Generate the graded video and action log from this folder.

```sh
uv run --frozen --extra players python -m worlds.headless --env shop --output wins
```

[Training code](train.py) · [Results on fresh seeds](report.json)
