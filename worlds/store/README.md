# Store

Buy one thing from a web shop, seen only as screenshots. Twenty-four listings over four pages, each sold in three sizes, with ratings, review counts, stock and two delivery speeds. [Shop](../shop/) showed two kettle cards.

![The reference shopper placing the best order](preview.gif)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/Store-v0")
page, info = env.reset(seed=0)  # info["brief"]: what to buy
page, reward, done, _, info = env.step(env.unwrapped.MOVES.index("open 3"))
```

- **Picture:** 1024x768, the page you are on: search results, a product page or the cart.
- **Brief:** a minimum size, sometimes a feature, at least 4 stars from at least 50 reviewers, a delivery deadline, and the lowest total including delivery.
- **Clicks:** `open 1` to `open 6`, `next page`, `previous page`, `sort by price`, `back`, `option 1` to `option 3`, `add to cart`, `cart`, `remove 1` to `remove 3`, `standard delivery`, `express delivery`, `place order`. A click the page does not offer is wasted. 80 clicks at most.
- **What is only on the product page:** the sizes and their prices, the feature, stock, delivery costs and days, and the free-delivery threshold. Results show a "from" price.
- **Verdict:** `best order`, `costs more than needed`, `arrives late`, `not what was asked for`, `ordered more than one item` or `no order placed`.
- **Every visit** has one answer at least $1 cheaper than the next, never a sponsored listing, with at least five in-stock listings that start cheaper.

`worlds.store.replay(seed, actions)` regrades any saved visit. `solve(env)` is the reference shopper, who knows the catalogue.

## Film a model's attempt

```sh
uv run --frozen --all-extras python -m worlds.store.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
```
