# Rubik and Mirror through Codex

GPT-6.3 Astra on the six Rubik tiers and the three tiers of Mirror from
`worlds/bench/extra.py`, three scrambles a tier, run through the Codex command line instead of
the OpenAI API:

```
uv run --frozen --all-extras python -m worlds.bench.extra \
  "command:python -m worlds.bench.codex gpt-6.3-astra" \
  --env rubik --output evals/codex --parallel 3
```

and the same with `--env mirror`. Scores are in [results.md](results.md).

How these runs differ from the API runs in `evals/extra`:

- They went through Codex 0.179.0, signed in to a ChatGPT plan. No API key was used, so cost reads $0.00.
- Codex adds its own instructions and picks the reply and reasoning settings.
- Codex cannot be stripped of every tool. Its shell, apps, plugins and memories were switched off, the model was told to answer from the pictures alone, and any reply that used a tool is thrown out.

So the numbers are not directly comparable with `evals/extra`.

## LipRead and VoiceLie

The same models were run on the three settings each of LipRead and VoiceLie, six seeds a setting, with `--env lipread --env voicelie`. No saved call failed or timed out. The scores are in [results.md](results.md) and in the two worlds' READMEs.

LipRead `12-look-alike` was added later and run the same way, six seeds a model. No call failed, timed out or was refused.

LipRead `12-mumbled` and `12-look-alike-clear` were added after that and run the same way. No call failed, timed out or was refused.

LipReadNASA was run the same way with `--env lipnasa`, six seeds on each of its four settings. No call failed, timed out or was refused. `write` scores the share of words right, so its row in [results.md](results.md) is a mean score, not a share of wins.

CottageBowlReal was run the same way with `--env cottagebowl_real`, six seeds on each of its five tiers. No call failed, timed out or was refused. Every model won every round on the three coarse tiers; the two finer tiers are in `results.md`.

HotelRoomQuake and Sudoku1000 were run the same way with `--env hotelquake --env sudoku1000`: 6 shaking and 3 quiet rounds, and 6 seeds on each of three sizes. No call failed, timed out or was refused. The hotelquake `shaking` row is a mean of 0, 0.5 and 1 grades and the sudoku1000 rows are mean shares of cells right, not shares of wins.

Vinyl was run the same way with `--env vinyl`, six seeds on each of its three sizes. No call failed, timed out or was refused.

Longword, Geoguesser and TimedReply were run the same way with `--env longword --env geoguesser` and, one call at a time (`--parallel 1`), `--env timedreply`: six seeds on each of four keyboard rules and three rooms, and six timed replies. No call failed, timed out or was refused. TimedReply's time is the whole call, including the command line program starting up.

## GPT-6.1 Terra

GPT-6.1 Terra replaced Gemini Helium Medium as the third model on the site. It was run the same way,
on the ChatGPT subscription with every tool off:

```sh
CODEX_LOG=evals/codex/usage-terra.log uv run --frozen --all-extras python -m worlds.bench.extra \
  "command:python -m worlds.bench.codex gpt-6.1-terra" --env <environment> --parallel 3 --output evals/codex
```

Its Cameraman and Backwards rows are in `evals/cameraman-v1/codex/` and `evals/bench/`
(`python -m worlds.bench`), and its Alarm runs in `evals/alarm/`.

- The first runs included submission-tool refusals. See the audit below for the replacements.
- Every row lists its `requests`; what each one sent is in `replies/inputs/`. Only the pictures of
  the attempt shown on the site are kept, to keep the repository small.

## Audit fixes

- Terra's 24 replies that said the `submit_plan` tool was unavailable were asked again with the current adapter note (Mirror, Vinyl, Maze, Retro, Backwards). Mirror went from 0 to 1 of 9; the rest did not change.
- Poker is now 35 real televised hands in six matches, one conversation per match (variant = match id): GPT-6.3 Astra 22 of 35, GPT-6.1 Terra 25 of 35, tools off. Baselines: no pictures 13 of 35 (`evals/blind/`), always player 0 19 of 35, always the river caller 6 of 14. The 16-hand rows below are removed with the drawn hands. Claude Fable 5.2 was run afterwards through Claude Code, tools off: 22 of 35, 0 failed calls (`evals/claude-code/`).
- A follow-up found four earlier replies that described a missing submission tool without naming `submit_plan`. We ran reversed chess moves in Backwards and all three 250×400 Maze seeds with a fresh cache and the corrected Codex note, tools off. All four inputs matched the original request hashes. Terra scored 12/24 on Backwards (all 12 forward, zero reversed) and 0/6 on Maze. The Backwards example shows the previously corrected reversed stack-machine attempt.
- Earlier: Poker was rerun for GPT-6.3 Astra (12 of 16) and GPT-6.1 Terra (11 of 16) with the board, betting and commentary taken out of the prompt. The earlier Poker rows in `evals/extra/` used the old prompt and are removed. Fable is not rerun.
- The Lip Read `choice` rows are removed: see `evals/blind/README.md`.

## Maze at 100x150 and 250x400

Maze's rounds were made ten times wider and taller, capped at 250x400 cells, so the three smaller sizes (10x15, 25x40, 60x100) became 100x150 and their saved rows were removed. GPT-6.3 Astra and GPT-6.1 Terra were run on both sizes with `--env maze`, three seeds each: 0 of 6 for both. GPT-6.3 submitted an empty walk on five rounds and walked into a wall after two steps on the other; Terra answered within seconds with an empty walk or a sentence saying it could not find one. Fable 5.2 was run afterwards on both sizes through Claude Code, tools off: 0 of 6 (`evals/claude-code/`). At 100x150 it thought for 10 to 15 minutes a round: seed 0 gave no reply within the 900-second limit on two tries and is scored 0, seed 1 submitted 14 steps that stay on open floor and stop far short of the goal (the shortest walk is 1,366), and seed 2 walked into a wall on its first step. At 250x400 it submitted an empty walk on all three rounds within 20 seconds. Its three earlier 250x400 rounds in `evals/extra` (0 of 3, through the API) are kept.

## Keysound: the typed note

The 309-key note in `worlds/keysound/takes/note` was run with `--env keysound`, three attempts a model, as seven spectrogram pictures with no labelled practice. The prompt says what the recording is and asks for a best guess at every key. GPT-6.3 Astra sent three invented notes (23%, 20%, 20%). GPT-6.1 Terra declined in all three saved attempts and in three earlier ones with the same prompt (15%). The score counts matching keys in order, so unrelated English text of the same length scores about 22%: none of these attempts read the note. An earlier prompt without that request drew one invented note from Astra and a refusal from Terra; those replies are not kept.

PenRead was run for GPT-6.1 Terra with `--env penread`, all 12 clips: 0 of 12. No call failed, timed out or was refused. It answered each clip in 4 to 13 seconds, seven times with `hello`.
