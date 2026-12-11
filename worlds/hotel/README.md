# Hotel checkout

What can you take home when you leave Hotel Linden? Pack all the items included in the stay. Leave the hotel's property and anything that would incur a charge.

![Code-driven policy checking out of a standard room](preview.gif)

| Item | Standard stay | Pantry included |
|---|---|---|
| Wrapped soap, hotel postcard | Pack | Pack |
| Spring water, salted almonds | Leave | Pack |
| Bath towel, hair dryer | Leave | Leave |

## Run a checkout

From the repo root or this folder, generate the standard stay (seed 42) or the pantry-included stay (seed 200000). Each command takes all six actions in Python and renders a fresh simulator replay to MP4. The JSON alongside it contains the actions and verified suitcase contents.

```sh
uv run --frozen --extra players python -m worlds.headless --env hotel --seed 42 --output standard
uv run --frozen --extra players python -m worlds.headless --env hotel --seed 200000 --output included
uv run --frozen --extra players python -m worlds.headless --replay standard/hotel.json --output replay
```

## Train or evaluate an agent

Import `worlds` and create `gymnasium.make("Whim/HotelCheckout-v0")`. The seed selects the rate and item order. To compare rates on identical item orders, reset with the same seed and an explicit `options={"rate": "standard"}` or `options={"rate": "pantry-included"}`. The RGB observation shows the current item, its tag, the departure card and previous decisions. Action 0 leaves the item and action 1 packs it. Each correct decision earns +1 and each mistake earns −1. At checkout the simulator compares the bag with the complete allowed set. A perfect bag scores 1, and a mismatch reports the missing and extra items.

```sh
uv run --frozen --extra players python -m worlds.hotel.train --output hotel-training
uv run --frozen --extra agent-eval python -m worlds.hotel.mcp --seed 42
```

The trainer updates a Q-table from the rewards and two visible color swatches (room rate and item category). On 100 held-out seeds, the untrained policy made 3 perfect checkouts. After 96 training episodes, the frozen policy made 100. The test varies the rate and item order within the same six-item inventory and two known policies.

For an MCP agent, use the second command as its stdio server. Prompt it to pack every item it may take home for free according to the departure card. `observe()` returns the board and `decide(choice="pack" | "leave")` advances one item and returns the next image.
