# LipReadNASA

Read a real person's lips. The observation is a silent close-up of 400x400 frames at fifteen per second, about two to four seconds long, of an astronaut saying one phrase at a news conference. With it comes a list of phrases, and the agent submits which phrase was said; in the open setting there is no list and the agent writes the words.

![A close-up of the speaker saying a phrase beside a list of four, then the one he said is marked](preview.gif)

Nothing in the picture is drawn or animated: the frames are cut from the recording, and the answer is what the recording's own sound says, which the agent never gets.

Where the clips come from:

- **The footage.** [NASA Astronaut Don Pettit Post-Flight News Conference](https://commons.wikimedia.org/wiki/File:NASA_Astronaut_Don_Pettit_Post-Flight_News_Conference.webm) on Wikimedia Commons, a 3840x2160 NASA recording in the public domain.
- **The words.** The sound was transcribed with word timings (Whisper `small.en`) and split into phrases at pauses. Each phrase's sound was then transcribed again on its own by a larger model (`medium.en`), and only phrases where the two agree word for word were kept. Two phrases that both models agreed on but that read like mishearings were dropped by hand. A third transcriber then heard the same words in 24 of the 31 clips once fillers, repeats and word splits are set aside. In the other seven it differed by one small word, mostly the first: "and" or "but" where it heard "uh" or nothing, "can" for "could", "is" for "as", "eye" for "IR". It also heard what the transcripts leave out: an "uh" or a repeated word such as "and and" or "I I" in about half the clips. Nobody has checked the transcripts by ear.
- **The cut.** A clip runs from just before the phrase's first sound to just after its last, taken only from the close-up camera, with phrases that stall for more than 0.45 seconds or run past four seconds left out. The crop follows the face, found in every frame and smoothed, and is scaled from about 1000 pixels across to 400.
- **The library.** 31 clips, stored as `clips/*.webp` with their words, word timings and place in the recording (`from` and `to`, in seconds) in `clips/clips.json`.

How a round is made:

- **The list.** Every listed phrase is another clip's phrase, so all of them are things the same man said in the same hour. With `alike=True` the list is the phrases nearest in length to one drawn at random, so the clip's length says little; otherwise it is drawn from the whole library.
- **The clip.** The phrase shown is drawn from the finished list, so the list alone does not point to it.
- **The seed** fixes the list, its order and the clip.

```python
env = gym.make("Whim/LipReadNASA-v0")
video, info = env.reset(seed=1)  # (frames, 400, 400, 3) uint8; info["sentences"]
*_, verdict = env.step(candidate)  # {"success", "reason", "picked", "said"}
```

`gym.make("Whim/LipReadNASA-v0", choices=12, alike=True)` changes how many phrases are listed (2 to 16) and whether they match in length. With `write=True` there is no list: the agent submits the words as text, and the reward is the share of the spoken words it got right in order (one minus the word error rate, never below zero); `success` needs every word. `worlds.lipnasa.VARIANTS` names the four settings the benchmark uses: `4-any-length`, `8-same-length`, `12-same-length` and `write`. `worlds.lipnasa.replay(seed, candidate)` grades a saved answer on the same clip and list.

The repo also has [LipReadReal](../lipread/), which uses six clips from an interview with written near-miss sentences.

Limits: the written score counts the seven uncertain small words above as wrong if the agent hears them the other way; one speaker and 31 clips, so a model that has seen many rounds could learn the clips; and there is no reference reader.

## How models do

Six seeds a setting, every tool off, the Claude models through Claude Code and the Astra models through Codex ([evals/claude-code](../../evals/claude-code/), [evals/codex](../../evals/codex/)). The list settings show wins of six; `write` shows the six word scores added up.

| Setting | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 | GPT-6 Astra | GPT-6.3 Astra |
|---|---:|---:|---:|---:|---:|---:|
| `4-any-length` | 3 | 1 | 3 | 6 | 6 | 6 |
| `8-same-length` | 0 | 0 | 1 | 0 | 5 | 6 |
| `12-same-length` | 1 | 0 | 2 | 3 | 3 | 6 |
| `write` | 0.00 | 0.00 | 0.12 | 0.00 | 0.29 | 0.12 |

GPT-6.3 Astra names every listed phrase and writes almost none of the words: on `write` every model answers with a fluent sentence that shares at most a word or two with what was said. So the lists are solved by the top model and writing is beyond all six.

The list wins come from the clip. Shown the clip of another phrase on the same `12-same-length` list, GPT-6.3 Astra named the phrase of the clip it was shown 6 times of 6; shown the first frame held still, it named the right phrase once in 6.

`write` seeds 2 and 3 draw the same clip, so that setting covers five clips, not six.
