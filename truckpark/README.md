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

## Train SmolVLM on the final braking decision

Six scripted drive calls back an aligned trailer to one of three distances from the rear stop. SmolVLM-256M-Instruct sees a fixed crop of the bay, the parking goal, and the three allowed moves. It chooses a single token to brake now, reverse one second then brake, or reverse two seconds then brake. The simulator executes the move and awards its usual parking reward. This experiment measures braking on a staged straight approach. Full-episode driving and steering are separate tasks.

For each of 24 practice situations, the trainer restores the same start and tries each move once. These 72 simulator returns define a small contextual bandit. PyTorch differentiates the expected return under the model's three-token probability distribution. The optimizer updates the three pretrained language output rows for A, B, and C (1,728 parameters), leaving the vision encoder and language backbone frozen. Caching their activations makes the experiment practical on a CPU.

Run from the repository root on Linux with Python 3.12:

```sh
uv venv --python 3.12 ~/dockyard-vlm-env
uv pip install --python ~/dockyard-vlm-env/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
uv pip install --python ~/dockyard-vlm-env/bin/python '.[players]' transformers==4.51.3
~/dockyard-vlm-env/bin/python -m truckpark.train_vlm --output smolvlm-practice
```

The runner loads a pinned, public pretrained model and writes the learned rows, paired test trajectories, and grades. Pass `--model-path DIRECTORY` to use a local copy of the same model revision. To evaluate the included checkpoint without practice, add `--checkpoint evals/dockyard-vlm/action_rows.safetensors` and choose a fresh output directory. The base and updated model see the same images and prompt on 12 held-out simulator seeds at three braking distances. Every decision is verified by replaying the scripted prefix and chosen controls in a fresh simulator.

[Results and checkpoint](../evals/dockyard-vlm) · [Pretrained model](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)
