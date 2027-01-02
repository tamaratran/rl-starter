# No-pictures baseline

The same requests as the benchmark, sent with every picture taken away
(`worlds/bench/blind.py`), to GPT-6.3 Astra on the ChatGPT subscription through Codex, tools off.
An environment about its pictures should score at chance here.

    python -m worlds.bench.extra \
      "command:python -m worlds.bench.blind python -m worlds.bench.codex gpt-6.3-astra" \
      --env poker --no-cache --output /tmp/blind

Write to a folder of its own: the result file is named after the wrapped model.

| Environment | With pictures | No pictures | Reading |
|---|---:|---:|---|
| Grocery 3D, the rush | 9 of 12 | 0 of 12 | Six seeds each at eight and sixteen lanes, with walking time and arriving shoppers. The earlier fixed queues scored 12 of 12 and 0 of 12. |
| lipread_real, choice (the earlier interview clips) | 6 of 6 | 6 of 6 | Answerable from the list: the decoys are edits of the true sentence. Rounds removed. |
| lipread_real, transcribe (wildlife biologist clips) | 2% of words | 1% of words | Nothing to give away: the model reads almost nothing with the clip either. Without pictures it asks for them; the 1% is a word one refusal shares with a line. |
| poker, old prompt | 13 of 16 | 13 of 16 | The board, betting and commentary in words gave it away. Prompt cut to the picture. |
| poker, new prompt (16 hands, 12 of them drawn; since replaced) | 12 of 16 | 10 of 16 | Player 0 wins 9 of the 16 hands; 16 hands cannot tell 12 from 10. Those rows are removed. |
| poker, 35 real hands | 22 of 35 | 13 of 35 | Below the 19 of 35 that always picking player 0 gets. Without pictures it only has the earlier reveals of the match. |
| hotelreal | 6 of 6 | 4 of 6 | Mostly common sense about what a guest takes. |
| longword | 15 of 24 | 12 of 24 | The rule is in the prompt; the picture adds little. |
| cups_real | 5 of 6 | 1 of 6 | Chance. |
| retro_real | 6 of 6 | 0 of 6 | |
| eyeread | 1 of 1 | 0 of 1 | |
| geoguesser | 11 of 18 | 0 of 18 | |
| weigh, GPT-6.3 Astra | 9 of 18 | 2 of 18 | Runs in `evals/blind/weigh/`. Guessed 250 to 350 g every time. |
| weigh, Claude Fable 5.2 (Claude Code) | 8 of 18 | 2 of 18 | Guessed 180 to 300 g. |
| weigh, GPT-6.1 Terra | 8 of 18 | 2 of 18 | Guessed 350 or 400 g. One fixed guess wins at most 3 of 18. |
| bagsreal | 11 of 12 | 6 of 12 | Chance: it said `right` all 12 times, and each pair is asked in both orders. |
| mirror | 4 of 9 | 0 of 9 | |
| vinyl | 17 of 18 | 0 of 18 | |
| penread | 10 of 12 | 0 of 12 | |
| cottagebowl3d, two bowls | 3 of 6 | 0 of 6 | With the walk-through renderer. |

Grocery rows are in `grocery3d-gpt-6.3-astra.jsonl`. The blind adapter removed the pictures from each request, and the saved inputs list none. The saved prompts and schemas match the corresponding simulator histories.

Rows are in `gpt-6.3-astra.jsonl`; Bags, which has its own runner (`worlds/bench/bagsreal.py`), in `bagsreal-gpt-6.3-astra.jsonl`. Cottage Bowl 3D rows are in `cottagebowl3d-gpt-6.3-astra.jsonl`. One model, one run each. Not checked this way: the core
environments, the other 3D ones, Sudoku 1000 (text only), Alarm, Keysound, Timed Reply.

Poker caveat: only 4 of its 16 hands (0, 5, 10, 15) are stills from real footage. The other 12 are drawn tables of invented hands, and the drawing itself shows the board, the pot, the betting and a commentary line, so cutting the prompt did not take those words away from the model. On the 4 real hands Astra got 4 and Terra 3; on the 12 drawn ones both got 8.

## VM agents

GPT-6.3 Astra played one selected round per task through Codex on the original worlds
(`4fed4558`). The VM received no PNGs or reference video. Image tools returned
`[picture withheld]` and saved no pictures inside the VM. The host kept its own
render log. Each attempt exited successfully and used only VM tools.

The comparison uses the same round with pictures, including the first take on
Cameraman. Round numbers start at zero. These checks cover one example per task.

| Task | Round | With pictures | Without pictures |
|---|---:|---:|---:|
| Last Alarm | 1 | 80.0% | 0.0% |
| Cameraman | 0 | 80.6% | 11.3% |
| Concert | 0 | 100.0% | 0.0% |
| Cottage Bowl 3D | 5 | 100.0% | 0.0% |
| Dockyard | 4 | 100.0% | 0.0% |
| Grocery | 0 | 100.0% | 16.7% |
| Hotel Room Earthquake (in the hotel room, before the split) | 4 | 100.0% | 0.0% |
| Labyrinth | 0 | 100.0% | 0.0% |
| Mirror | 0 | 100.0% | 33.3% |
| Spacewalk | 0 | 100.0% | 0.0% |

Hotel Room and Earthquake (the office) were checked on every round when they were split
(`worlds/hotelroom/agent.py`, `worlds/earthquake/agent.py`), again with GPT-6.3 Astra
through Codex. All 15 attempts exited successfully and used only VM tools.

| Task | Rounds | With pictures | Without pictures |
|---|---:|---:|---:|
| Hotel Room | 6 | 100.0% | 0.0% |
| Earthquake, shaking rounds | 6 | 25.0% | 0.0% |
| Earthquake, quiet rounds | 3 | 100.0% | 66.7% |

A quiet Earthquake round is won by packing and leaving, which needs no picture; the
shaking only shows in the picture, and without it no shaking round scored.

Last Alarm was checked again when its hub was moved into a rendered bedroom, on all five
alarms with tools off (`python -m worlds.alarm.play codex:gpt-6.3-astra --blind`, saved in
`evals/alarm-room/blind/`). The station's reading is only on the screen, so without pictures
no alarm scored.

| Task | Rounds | With pictures | Without pictures |
|---|---:|---:|---:|
| Last Alarm, bedroom | 5 | 48.0% | 0.0% |
