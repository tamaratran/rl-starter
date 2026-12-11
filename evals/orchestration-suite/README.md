# Controller and frozen workers across nine environments

The benchmark runs the same worker selection, sandbox test and revision protocol on every active task variant. Each worker sees the starting observation and the objective and supplies the entire action sequence through a structured API tool. The controller chooses a worker, chooses to submit or test the draft, and may request one revision from the same worker after a failed sandbox test. The final plan starts again from the original seed. A separate Gymnasium replay determines success.

## Results on the 54 matched starts

| Strategy | Wins | Worker calls | Sandbox tests | Revisions | Mean utility |
|---|---:|---:|---:|---:|---:|
| Astra direct | 44 | 54 | 0 | 0 | 0.7748 |
| Fable direct | 41 | 54 | 0 | 0 | 0.7193 |
| Always test Astra | 47 | 64 | 54 | 10 | 0.8130 |
| Always test Fable | 43 | 67 | 54 | 13 | 0.7367 |
| Untrained controller | 41 | 60 | 25 | 6 | 0.7102 |
| Dockyard-trained controller | **48** | 63 | 51 | 9 | **0.8328** |
| Suite-trained controller | 45 | 55 | 18 | 1 | 0.7893 |

The suite-trained controller gained five Dockyard wins over the initialized controller and lost one Concert start. Its single revision fixed a Dockyard plan that hit the north doorpost. On its three other solvable misses it submitted Astra's first plan without testing. One Concert move knocked someone down and two depth-three Pyraminx sequences ended after three twists with the faces still scrambled.

The Dockyard-trained controller won every start for which either worker supplied a successful first or revised plan. It recovered the Concert failure by testing Astra, and chose Fable for both difficult scrambles the suite-trained controller missed. On one of those scrambles Fable needed a revision. Neither worker passed either Cameraman layout. Astra's six revised takes had worst-frame errors between 7.8% and 14.6%, above the 4.5% limit.

### Suite-trained results and separate previews

Each link opens the first held-out seed for that variant. Parentheses give wins across all three seeds. The [variant table](variants.csv) includes all seven strategies, the [report](report.json) includes stopping reasons and call counts, and the [decision and action log](runs.jsonl) records all 378 trajectories.

| Environment | Preview and wins |
|---|---|
| Dockyard | [Straight](previews/dockyard/straight.mp4) (3/3), [angled](previews/dockyard/angle.mp4) (3/3), [forward correction](previews/dockyard/pullup.mp4) (3/3) |
| Concert | [Reach the friend](previews/concert/default.mp4) (2/3) |
| Pyraminx | [One twist](previews/pyraminx/depth-1.mp4) (3/3), [two](previews/pyraminx/depth-2.mp4) (3/3), [three](previews/pyraminx/depth-3.mp4) (1/3) |
| Cameraman | [Studio](previews/cameraman/studio.mp4) (0/3), [reverse marks](previews/cameraman/reverse-marks.mp4) (0/3) |
| Spacewalk | [Repair and return](previews/spacewalk/default.mp4) (3/3) |
| Hotel | [Standard](previews/hotel/standard.mp4) (3/3), [pantry included](previews/hotel/pantry-included.mp4) (3/3) |
| Grocery | [Cash cart](previews/grocery/cash-cart.mp4) (3/3), [card basket](previews/grocery/card-basket.mp4) (3/3) |
| Shop | [Compare](previews/shop/compare.mp4) (3/3), [buy](previews/shop/buy.mp4) (3/3), [cancel](previews/shop/cancel.mp4) (3/3) |
| Marble | [Park and hold](previews/marble/default.mp4) (3/3) |

## Inputs and controls

| Environment | Cases and worker input | Worker output |
|---|---|---|
| Dockyard | Straight, angled, forward correction. Yard image, geometry and initial dashboard. | Up to 36 steering, speed and duration commands, with repeat counts. |
| Shop | Compare, buy by deadline, cancel. Receipt image and task instruction. | Select, quote, order, cancel or finish. |
| Marble | Track image, initial position, speed and target, plus the dynamics. | Left, level and right tilts. |
| Hotel | Standard or pantry-included. Departure card and the six items listed in order on the room image. | Six pack or leave decisions. |
| Grocery | Cash cart or card basket. Basket, payment and lane board. | Eligible lane numbers and one lane to join. |
| Spacewalk | Initial flight display, thrust and braking rules. | Thrust, brake, coast or latch each tick. |
| Concert | Floor map, friend, crowd and time limit. | A pace and direction per move. |
| Pyraminx | One-, two- or three-twist scramble. Visible unfolded puzzle and twist convention. | Up to ten named twists. |
| Cameraman | Studio or reverse marks. Opening camera view and settings plus the first reference frame for all six cuts. | Six absolute pan, tilt and zoom settings. |

Workers use low effort and a 4,096-token output budget. Revision receives the initial scene, previous plan, sandbox verdict and per-command feedback. The worker chooses every physical control. The case name, objective and observation are public. Seeds, reference policies and solutions are withheld from the workers.

## Design

The practice split uses seeds 14001 and 14002 for each of the 18 variants (36 starts). The test split uses seeds 970101 through 970103 (54 starts), disjoint from this training and the original Dockyard experiment. Both workers supply a first attempt on each start. Each failed draft receives one revision to record the alternative available to the controller. Identical requests share the sampled provider response across policies.

The suite trainer updates 1,152 parameters in two answer-token rows of SmolVLM-256M-Instruct. Its objective is mean win minus 0.04 per worker call and 0.01 per sandbox test, using the recorded practice tree. Worker weights and all other controller weights remain fixed. Direct workers, fixed test-and-revise rules, the initialized model, the previously trained Dockyard model, and the new suite model face the same held-out worker samples. Both learned checkpoints use deterministic argmax decisions. Utility costs are experimental units. Reported calls are the calls an individual policy would use.

Each variant has three test seeds. Seed variation can generate repeated observations, especially short scrambles. One of the nine test Pyraminx images also occurred in practice, so both workers' matching requests reused the practice replies. Shop comparison and purchase tasks can show the same offers with different objective text. The benchmark measures these named cases and this sample of worker replies.

## Reproduce

Use the [CPU environment for SmolVLM](../../truckpark/README.md#train-smolvlm-on-the-final-braking-decision) and run these commands from the repository root. Pass a local copy of the pinned backbone with `--model-path` for fully offline inference.

```sh
D=evals/orchestration-suite
~/dockyard-vlm-env/bin/python -m worlds.orchestration.suite --practice "$D/practice.json" --test "$D/test.json" --output suite-rerun
uv run --frozen --extra players python -m worlds.orchestration.suite_replay suite-rerun/runs.jsonl --videos suite-rerun/previews
```

To evaluate the saved checkpoint directly, replace `--practice "$D/practice.json"` with `--checkpoint "$D/controller.safetensors"`. The replay command needs only the numeric action logs and the simulators. It regrades every episode and films the first held-out start of each variant for the suite-trained controller, including losses.

To sample new frozen workers, set OPENAI_API_KEY and ANTHROPIC_API_KEY and use an empty worker cache. The two collection commands use the same declared data splits. The corpus records model, response ID, usage, tool arguments and completion status when available. A worker event's `request_hash` identifies its complete recorded reply in [test.json](test.json).

```sh
~/dockyard-vlm-env/bin/python -m worlds.orchestration.suite_collect --split practice --cache worker-cache --output practice.json
~/dockyard-vlm-env/bin/python -m worlds.orchestration.suite_collect --split test --cache worker-cache --output test.json
```
