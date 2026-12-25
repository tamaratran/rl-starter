# Spacewalk practice results

> **Recorded under earlier rules.** These results were recorded before Spacewalk gained truss obstacles, speed-2 momentum and an N2 propellant limit (commit `8fc0c86d`). The current simulator no longer reproduces them, so they are kept as history and are not regraded by the tests. To replay them, check out the commit before that change (`git checkout 8fc0c86d~1`).

The flight rules read four features from the RGB observation. In the final set of 100 distinct station layouts, the policy copied from one failed Claude run won 0 flights. The best of nine Claude proposals won 44. Searching for action changes on the 12 practice layouts raised the final test score to **96/100**. Every grade comes from replaying the actions in a fresh simulator.

## Live Sonnet 4.6 flights

In each pair, a fresh model context saw the same initial image, task and controls. One run received the frozen flight instructions. The model chose one tool call per turn. Each frame with instrument labels repeated the signs of the target offset and drift as decoded from the image.

| Layouts | Display | Rules supplied | Wins without instructions | Wins with instructions |
| --- | --- | --- | ---: | ---: |
| 770001, 770002 | Original | Claude proposal | 0/2 | 0/2 |
| 880000, 880001 | Original | Reward-refined | 0/2 | 0/2 |
| 880000, 880001 | Labeled | Reward-refined | 2/2 | 1/2 |

With labels on layout 880000, the instructed pilot returned in 16 actions versus 21 without instructions. On 880001, the instructed pilot repaired the panel but ran out of oxygen. The pilot without instructions returned in 22 actions. Executing the frozen rules directly in Python won both of those layouts. The live runs provide no evidence of a higher win rate from supplying the rules on these starts.

The [training directory](training/) contains the submissions, practice feedback, selected rules and both held-out reports. The [live directory](live/) contains every paired flight, including losses. Each trace records response IDs, tool inputs, actions, and the simulator verdict.

From the repo root, render the live 16-action win or regrade any other trace:

```sh
uv run --frozen --extra players python -m worlds.headless \
  --replay evals/spacewalk/live/display-warm-880000.json --output replay
```

[Reproduce the training run or start a live flight](../../worlds/spacewalk/#train-flight-rules-from-a-failed-vision-agent-run).
