# VoiceLie

Catch the guest who changed their story, by voice. A necklace went missing from a house party during a power cut, and every guest phoned an anonymous tip line twice. Each call is one sentence that places the caller in one of eight parts of the house. One guest's two calls put them in two different places. The agent names that guest's two recordings.

![Four calls as spectrograms, each a voice's harmonics over about two seconds](preview.png)

A voice does not reliably give a lie away, so nothing here asks for that. The lie is in the words, which are given as text; the voice only says which two calls came from the same person. Going by the words alone always leaves at least two candidate pairs per guest.

What is modelled:

- **The voices.** Twelve speakers, six lower and six higher, each recorded saying all 24 sentences with [Piper](https://github.com/OHF-Voice/piper1-gpl) and stored in `voices.npz` at 16 kHz with telephone companding. A guest's pitch moves by a few semitones between their two calls, as it does between any two sentences.
- **The calls.** Each call has its own level, handset colouring, hiss and silence either side. On a phone line the voice is cut to about 300 to 3,400 Hz; a bad line adds more hiss and mains hum.
- **The stories.** Each place has three sentences: one names it, two imply it. An honest guest says two different sentences about one place. Several guests share a place, and at least one honest guest was in each of the liar's two places.

```python
env = gym.make("Whim/VoiceLie-v0")
track, info = env.reset(
    seed=1
)  # every call in order, float32 at 16 kHz, silence after info["samples"]
(
    info["recordings"],
    info["statements"],
    info["spans"],
)  # each call, its words, its place in the track
pictures = (
    env.unwrapped.pages()
)  # each call as a labelled spectrogram, for models without hearing
*_, verdict = env.step([3, 8])  # {"success", "reason", "picked", "liar", "guests"}
```

`gym.make("Whim/VoiceLie-v0", callers=6, voices="alike", line="bad")` changes the number of guests (3 to 6), whether their voices are far apart in pitch (`distinct`), drawn from all twelve (`mixed`) or all lower or all higher (`alike`), and the line (`clean`, `phone`, `bad`). `worlds.voicelie.VARIANTS` names the three settings the benchmark uses. `worlds.voicelie.replay(seed, action)` grades a saved answer on the same calls.

`worlds.voicelie.solver.listen(recordings, statements)` is a reference listener that uses the audio alone. It measures each call's pitch and average spectrum, pairs the calls so the voices differ least, and names the pair whose sentences disagree. Across seeds 0 to 29 it finds 30 of 30 liars among four distinct voices, 16 of 30 among six mixed voices and 7 of 30 among six alike voices on a bad line.

`python -m worlds.voicelie.build` records the voices again; its docstring has the steps. The voice model, `en_US-libritts_r-medium`, was trained on [LibriTTS-R](http://www.openslr.org/141/) (CC BY 4.0).

## Model results

Wins of six seeds a tier. The Claude models ran through Claude Code on a Max plan and the Astra models through Codex on a ChatGPT plan, with every tool off, so compare across the two with care. The saved attempts are in [evals/claude-code](../../evals/claude-code/) and [evals/codex](../../evals/codex/); all regrade to the same score with `replay`.

| Setting | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 | GPT-6 Astra | GPT-6.3 Astra |
|---|---:|---:|---:|---:|---:|---:|
| `4-callers-distinct` | 0 | 5 | 5 | 6 | 5 | 6 |
| `6-callers-mixed` | 0 | 3 | 2 | 2 | 0 | 2 |
| `6-callers-alike` | 1 | 3 | 2 | 2 | 2 | 3 |
