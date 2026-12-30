# Hotel Room

Pack your own things from a cluttered hotel room and leave everything else. About 33 things lie around four walls (desk, bed, bathroom, wardrobe). Ten are yours; many of the rest are the same kind of thing in another colour, or the same colour without the stripes. The room is a 3D scene: each view looks at one wall from inside the room, with the furniture, the floor and every thing ray-traced as solids with shading and shadows, so things on the floor near you look larger than things on the far shelf. [Hotel checkout](../hotel/) showed six labelled items one at a time.

![The reference guest packing their own things](preview.gif)

## Use with Gymnasium

```python
import gymnasium as gym
import worlds

env = gym.make("Whim/HotelRoom-v0")
picture, info = env.reset(seed=0)  # info["brief"]: "You brought: a green wallet, ..."
picture, reward, done, _, info = env.step((2, 480, 300))  # (move, x, y)
```

- **Picture:** 960x640. The wall you face, and your open suitcase along the bottom.
- **Moves:** 0 look left, 1 look right, 2 take the thing at (x, y), or put it back if the point is on it in the suitcase, 3 check out. x and y are ignored for the other moves. 60 moves at most.
- **Brief:** what you brought, by kind, colour and (for fabric) plain or striped. Nothing in the picture is labelled.
- **Verdict:** `packed everything`, `left something behind`, `took something that is not yours` or `never checked out`.
- **Every room** has at least six look-alikes, and nothing else looks exactly like a thing you brought. The suitcase holds 14 things.

**Suite:** `gym.make("Whim/HotelRoom-v0", **worlds.hotelroom.LARGE)` is two rooms, eight walls in all (walls 5 to 8 are the second room's desk, bed, bathroom and wardrobe), holding 66 things: 20 yours, 24 look-alikes and 22 fittings. The suitcase holds 24 and the stay lasts 120 moves. With more things than kinds, two kinds are yours twice in different colours. The benchmark runs it as the `8 walls` variant; saved stays carry `size`, so `replay(seed, actions, **size)` and the film rebuild the same suite. `Whim/HotelRoomQuake-v0` takes the same settings but has no larger benchmark variant. [Larger benchmark results](../../evals/larger/README.md)

`worlds.hotelroom.replay(seed, actions)` regrades any saved stay. `solve(env)` is the reference guest, who knows what is theirs.

## Film a model's attempt

```sh
uv run --frozen --all-extras python -m worlds.hotelroom.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
```

## Agent task

`worlds/hotelroom/agent.py` plays one room per attempt (`--round 0` to `5`) from a VM: `see()` and `move(move, x, y)` return the picture, and the sealed `stay.json` is graded by replaying its moves here. The room that shakes is its own environment now: [Earthquake](../earthquake/).
