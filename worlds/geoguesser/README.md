# Geoguesser

One photo taken inside a real family's home. Name the country.

![A kitchen in one of the 108 homes](preview.jpg)

GeoGuessr without the street: no road signs, no number plates, no landscape. The clues are the walls, the stove, the bed, the light and whatever the family owns.

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Geoguesser-v0", room="kitchen").unwrapped
picture, info = env.reset(seed=0)  # 1024x768
picture, reward, done, _, info = env.step(info["countries"].index("Nepal"))
```

- **Photo:** one room of one home, shrunk to fit 1024x768. `room` is `living room`, `kitchen` or `bedroom`, with 36 homes each. Seeds 0 to 35 show each home once.
- **Action:** an index into `info["countries"]`, the 51 countries the photos come from. No room has more than two homes from one country.
- **Verdict:** `right country`, or how many kilometres the middle of the guessed country is from the middle of the right one. `info` then gives the `country`, the `km` and the `photo`. `worlds.geoguesser.replay(seed, room, name)` regrades a country name.

## The photos

The photos are from [Dollar Street](https://www.gapminder.org/dollar-street) by Gapminder, which photographs the homes of families at every income in many countries, and are licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They were taken from the copy at [iamshnoo/dollarstreet](https://huggingface.co/datasets/iamshnoo/dollarstreet), keeping photos tagged only `Living room`, `Kitchen` or `Bedroom`, and shrunk to 1024 pixels. No photo shows a person: the nine that did were swapped for another photo of the same room, eight of them from the same country. `book.json` lists each photo's Dollar Street id, room and country.

The middle of each country is from Google's [countries.csv](https://developers.google.com/public-data/docs/canonical/countries_csv).

## How the models did

Six models, tools off, six homes per room (18 rounds each), choosing from 51 countries.

| Model | Won | Living room | Kitchen | Bedroom |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | 11/18 | 3 | 5 | 3 |
| Claude Sonnet 5.5 | 11/18 | 3 | 3 | 5 |
| Claude Opus 5.5 | 10/18 | 2 | 4 | 4 |
| Claude Fable 5.2 | 10/18 | 2 | 4 | 4 |
| Claude Haiku 5.5 | 10/18 | 3 | 4 | 3 |
| GPT-6 Astra | 8/18 | 2 | 4 | 2 |

The rows are in `evals/codex` and `evals/claude-code`. The photos are public, so a model may have seen them. `python -m worlds.geoguesser.film` films a model's saved guesses for one room.
