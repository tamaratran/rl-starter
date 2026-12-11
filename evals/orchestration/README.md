# Dockyard worker orchestration

A SmolVLM-256M-Instruct controller decides whom to ask, whether to test a plan, and whether to request another attempt. Astra (gpt-6-astra) and Fable (claude-fable-5-2) propose the complete drive sequences through their APIs. The controller never supplies steering, speed or braking values.

## Results on nine held-out starts

| Policy | Straight / 3 | Angled / 3 | Forward correction / 3 | Wins / 9 | Worker calls | Tests | Mean utility |
|---|---:|---:|---:|---:|---:|---:|---:|
| Astra direct | 3 | 3 | 2 | 8 | 9 | 0 | 0.8489 |
| Fable direct | 3 | 0 | 0 | 3 | 9 | 0 | 0.2933 |
| Untrained controller | 3 | 0 | 0 | 3 | 15 | 6 | 0.2600 |
| Trained controller | 3 | 3 | 2 | 8 | 9 | 4 | 0.8444 |
| Always test Astra | 3 | 3 | 3 | 9 | 10 | 9 | 0.9456 |
| Always test Fable | 3 | 0 | 0 | 3 | 15 | 9 | 0.2567 |

The initialized controller chose Fable on all nine starts. The trained controller chose Fable on two straight starts and Astra on the other seven. All four plans it tested passed. On forward-correction seed 970001, Astra exhausted its output budget before emitting a plan. The controller submitted the empty reply. The fixed Astra test rule requested another attempt and that revision parked. Fable exhausted its first-response token budget on all six steering starts. The results cover these prompts, a 4,096-token worker output budget and one shared sample per distinct request.

The nine held-out images were visually distinct by exact pixel comparison and none appeared in the six practice starts. The 54 strategy episodes used 25 distinct held-out API replies. [Full results](report.json) · [Decisions and replayable actions](runs.jsonl) · [Trained controller and Astra, angled approach](controller-angle.mp4) · [Direct Astra, forward correction](astra-pullup.mp4)

## Task and information

Each start runs the ordinary Dockyard simulator from rest. Workers get the image, physical limits, goal, and a measured dashboard with hitch and rear locations, headings and speed. A worker can submit up to 36 physical commands. An optional test runs those commands on a simulator copy. If the test fails, the controller can use the same worker once more, supplying its original plan, the verdict and the dashboard after each executed command. Passed tests and second attempts go directly to submission. The final grader starts from the original seed and runs the submitted plan. Invalid plans and replies with no commands earn zero.

The controller sees the initial image and the currently available decisions. After assigning a worker, it sees the worker identity and proposal. It sees a test verdict only if it requests a test. The environment and grader have no model dependencies. The orchestration loop accepts a decision function, a worker API function and a task adapter.

## Practice and evaluation

Practice covers two seeds for each of the straight, angled and forward-correction starts. Both workers attempt every start. Every failed first attempt gets one revision in the practice data. The trainer replays those outcomes and differentiates expected utility over all possible controller decisions. Utility is parking success (0 or 1) minus 0.04 per worker call and 0.01 per sandbox test. Those costs are experimental units. Raw wins, calls and tests are reported separately.

The trainer updates 1,152 pretrained parameters in the two answer-token rows of SmolVLM and freezes its backbone. The deployed controller selects the higher-scoring legal token at each decision. The workers' models receive no parameter updates. Training uses no reference parking maneuvers.

The paired evaluation uses three new seeds per start type. Direct-worker baselines submit their first plan. Fixed test-and-revise baselines always test and ask for one revision on failure. The learned and initialized controllers have identical options. Identical worker requests share a real API reply across strategies to isolate routing decisions from worker sampling noise. Call counts describe requests made by each policy, including replies shared across comparisons.

## Reproduce

Use the CPU environment from the [SmolVLM setup](../../truckpark/README.md#train-smolvlm-on-the-final-braking-decision) and run from the repository root. The following commands retrain from the recorded practice replies and run the resulting controller on the paired worker recordings. The pretrained model downloads on first use. Pass the same local model directory with `--model-path` to run entirely offline.

```sh
~/dockyard-vlm-env/bin/python -m worlds.orchestration.controller --practice evals/orchestration/practice.json --output controller.safetensors
~/dockyard-vlm-env/bin/python -m worlds.orchestration.evaluate --checkpoint controller.safetensors --recorded evals/orchestration/runs.jsonl --output offline-evaluation
```

To regrade and film the trained controller's angled approach using just the Gymnasium environment and the saved actions, extract its trace and run the headless renderer.

```sh
jq -c 'select(.strategy == "trained" and .case == "angle" and .seed == 970003) | .trace' evals/orchestration/runs.jsonl > controller-angle.json
uv run --frozen --extra players python -m worlds.headless --replay controller-angle.json --output controller-film
```

To collect fresh worker replies, provide OPENAI_API_KEY and ANTHROPIC_API_KEY. A new cache directory generates new billable requests. These commands save actual proposals, model identifiers, usage and replay grades.

```sh
~/dockyard-vlm-env/bin/python -m worlds.orchestration.practice --cache worker-cache --output practice.json
~/dockyard-vlm-env/bin/python -m worlds.orchestration.controller --practice practice.json --output controller.safetensors
~/dockyard-vlm-env/bin/python -m worlds.orchestration.evaluate --checkpoint controller.safetensors --cache worker-cache --output live-evaluation
```
