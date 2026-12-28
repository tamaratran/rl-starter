# Larger 3D worlds

Wins out of 45 rounds per model. Each world has six seeds except Dockyard, which has three seeds for each of three approaches.

| World | Variant | GPT-6.3 Astra | Claude Fable 5.2 | GPT-6.1 Terra |
|---|---|---:|---:|---:|
| Concert 3D | 1,320 people | 1/6 | 0/6 | 2/6 |
| Spacewalk 3D | 16 panels, 3 faults | 3/6 | 1/6 | 0/6 |
| Labyrinth | 16x12 board | 4/6 | 2/6 | 0/6 |
| Hotel Room | 8 walls | 5/6 | 5/6 | 1/6 |
| Cottage Bowl 3D | 4 bowls | 0/6 | 0/6 | 0/6 |
| Grocery 3D | 16 lanes | 3/6 | 2/6 | 0/6 |
| Dockyard 3D | busy yard, all approaches | 2/9 | 0/9 | 0/9 |
| **Total** |  | 18/45 | 10/45 | 3/45 |

## Saved rounds

[GPT-6.3 Astra](command-codex-gpt-6.3-astra.jsonl) · [Claude Fable 5.2](command-claude_code-claude-fable-5-2.jsonl) · [GPT-6.1 Terra](command-codex-gpt-6.1-terra.jsonl)

Each JSONL row includes the seed, variant, size, executed actions, simulator verdict and score. Each entry in `replies` corresponds to the request hash at the same index in `requests`. Spacewalk accepts several moves per reply and stores the model’s notes with its proposed moves.

The runs used the larger jobs from [the benchmark](../../worlds/bench/extra.py) at 4e877092 with tools off. Astra and Terra used the Codex subscription harness. Fable used Claude Code. The harnesses report zero per-call cost for subscription runs.

All 135 rounds replayed from the saved replies with matching request hashes and scores. The 11,069 requests used 11,066 live calls. Spacewalk seeds 2 and 4 had identical first requests, so each model reused its own first reply once. The simulator regenerates the views from the saved moves.
