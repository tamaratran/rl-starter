# Cups, Spacewalk 3D and the turning puzzles through Claude Code

These are the 24 Cups attempts per model (four variants, six seeds each) from
`worlds/bench/extra.py`, run through Claude Code instead of the Anthropic API:

```
uv run --frozen --all-extras python -m worlds.bench.extra \
  "command:python -m worlds.bench.claude_code claude-haiku-5-5" \
  --env cups --output evals/claude-code --parallel 2
```

and the same for `claude-sonnet-5-5`, `claude-opus-5-5` and `claude-fable-5-2`.

Spacewalk 3D (6 walks, up to 40 calls a walk, one helmet picture per call) was run the same way
with `--env spacewalk3d`, for `claude-opus-5-5` and `claude-fable-5-2` only.

Rubik (six tiers, up to 21x21x21) and Mirror (three tiers, three seeds a tier, up to six calls a
puzzle) were run the same way with `--env rubik` and `--env mirror`, for all four models.

How these runs differ from the API runs in `evals/extra`:

- They went through Claude Code 2.1.348, signed in to a Claude Max subscription. No API key was used.
- The model had no tools: no built-in tools, connectors, skills or settings files. Its only action
  was the structured reply that carries the answer.
- Claude Code chose the reply limit and the thinking settings. The benchmark's `max_tokens` is not
  passed on.
- The system prompt is one line from the adapter asking for the structured reply. For the turning
  puzzles it also says that the structured reply is the prompt's `submit_plan`, because the tool
  Claude Code offers has a different name.
- Token cost is not billed per call, so the cost row in `results.md` reads $0.00. Usage counts
  against the subscription's 5-hour and 7-day windows instead.

Because of these differences the scores are not directly comparable with the API runs in
`evals/extra`.

The prompts, the pictures (for Cups, every frame as its own picture) and the grading are the same
as in `evals/extra`. `results.md` is the table; the `.jsonl` files hold one row per attempt and
`replies/` holds the saved replies. Each saved Cups pick, each saved walk's moves and each saved
puzzle's turns were replayed in the simulator and gave the saved score.

## LipRead and VoiceLie

The same models were run on the three settings each of LipRead and VoiceLie, six seeds a setting, with `--env lipread --env voicelie`. No saved call failed or timed out. The scores are in [results.md](results.md) and in the two worlds' READMEs.

LipRead `12-look-alike` was added later and run the same way, six seeds a model. No call failed, timed out or was refused.

LipRead `12-mumbled` and `12-look-alike-clear` were added after that and run the same way. No call failed, timed out or was refused.

LipReadNASA was run the same way with `--env lipnasa`, six seeds on each of its four settings. No call failed, timed out or was refused. `write` scores the share of words right, so its row in [results.md](results.md) is a mean score, not a share of wins.

CottageBowlReal was run the same way with `--env cottagebowl_real`, six seeds on each of its five tiers. No call failed, timed out or was refused. Every model won every round on the three coarse tiers; the two finer tiers are in `results.md`.

HotelRoomQuake and Sudoku1000 were run the same way with `--env hotelquake --env sudoku1000`: 6 shaking and 3 quiet rounds, and 6 seeds on each of three sizes. No call was refused; two Opus 5.5 calls on Sudoku1000 `6 cells, 25 blanks` (seeds 1 and 4) timed out at 900 seconds and are scored 0. The hotelquake `shaking` row is a mean of 0, 0.5 and 1 grades and the sudoku1000 rows are mean shares of cells right, not shares of wins.

Vinyl was run the same way with `--env vinyl`, six seeds on each of its three sizes. One Opus 5.5 call (`4 notes, white keys`, seed 2) first failed with "Not logged in" and was run again; no other call failed, timed out or was refused.

Longword, Geoguesser and TimedReply were run the same way with `--env longword --env geoguesser` and, one call at a time (`--parallel 1`), `--env timedreply`: six seeds on each of four keyboard rules and three rooms, and six timed replies. No call failed or timed out. Nothing was refused. Geoguesser was run again after its photos that showed people were replaced. TimedReply's time is the whole call, including the command line program starting up.

Maze was run the same way with `--env maze`: three seeds on each of 100x150 and 250x400 cells, 0 of 6. The 100x150 seed 0 call gave no reply within 900 seconds on two tries and is scored 0; no call was rate limited or refused.

## Keysound: the typed note

The 309-key note in `worlds/keysound/takes/note` was run with `--env keysound`, three attempts, as seven spectrogram pictures with no labelled practice. Claude Fable 5.2 sent three invented notes (23%, 22%, 21%). Unrelated English text of the same length scores about 22%, so none of them read the note. An earlier prompt that did not ask for a best guess drew a refusal; that reply is not kept.
