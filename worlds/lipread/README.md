# LipRead

Read an animal's lips. The observation is a silent phone clip of 400x400 frames at twelve per second, four to seven seconds long, of an animal saying one sentence. With it come a chart of that animal making every mouth shape and a list of sentences. The agent submits which sentence was said.

![A cat's mouth moves through a sentence beside a list of eight, then the one it said is marked](preview.gif)

Animals do not talk, so the simulator owns the truth: a hidden sentence drives the mouth, and the answer is graded against it.

What is modelled:

- **The speech.** Each word is looked up in the CMU Pronouncing Dictionary (`words.txt`) and each sound takes one of 14 mouth shapes. Sounds that look alike share a shape: p, b and m; f and v; t, d, n, s and z; k, g, ng, h and y. Stressed vowels last longer and open wider, diphthongs glide between two shapes, and the pace and how wide the animal opens its mouth change with each clip.
- **The mouth.** The jaw drops as a piece down to the chin, the lips part, purse or spread, the upper lip lifts, and the tongue and front teeth show. Cows, goats and alpacas have no upper front teeth; the cat has both rows.
- **The animals.** Four photographs: a cow, an alpaca, a goat and a cat. Only the mouth moves; they do not blink.
- **The camera.** The phone drifts, rolls and zooms a little, the exposure wanders and each frame has grain. The shutter is open for most of a frame, so quick sounds blur into their neighbours.
- **The list.** A sentence is who, did what, to what, where or when, 14 choices each. Any two sentences on a list differ by at least three visible mouth shapes.
- **Look-alike lists.** With `close=True` the phrases that differ come from look-alike sets (`CLOSE`): "packed", "picked", "patched", "pushed"; "the boots", "the books", "the bats". Two sentences then differ by one to four mouth shapes, usually two, in a single phrase.
- **Mumbling.** With `mumble=True` the jaw drops about half as far as the chart shows while the lips move as before, and the task says so.
- **Restless animals.** On the two hardest settings the animal may chew before or after it speaks, with the jaw sliding sideways, and may pause mid-sentence; the phone shakes more.

```python
env = gym.make("Whim/LipRead-v0")
video, info = env.reset(
    seed=1
)  # (frames, 400, 400, 3) uint8; info["sentences"], info["chart"]
*_, verdict = env.step(candidate)  # {"success", "reason", "picked", "said"}
```

`gym.make("Whim/LipRead-v0", choices=12, alike=3, restless=True, animal="goat")` changes how many sentences are listed (2 to 16, or 14 when they share three phrases), how many of their four phrases every listed sentence shares (0 to 3; the sentence said is drawn from the finished list, so the list alone does not point to it), whether the animal chews and pauses, whether the differing phrases are look-alikes (`close`), whether it mumbles (`mumble`), and which animal speaks (drawn by the seed if not given). With `close=True` up to 16 sentences can share three phrases. `worlds.lipread.VARIANTS` names the six settings the benchmark uses; `12-mumbled` is `12-one-word` with the mumbling, and `12-look-alike-clear` is `12-look-alike` without it. `worlds.lipread.replay(seed, candidate)` grades a saved answer on a fresh clip. A reset renders the whole clip and takes about two seconds.

`worlds.lipread.solver.follow(video, sentences)` is a weak reference reader that uses the pictures alone. It steadies the camera, measures how much the mouth differs from the first frame, and names the sentence whose sounds would open and shut the mouth that way at a typical pace. It ignores lip rounding, teeth and tongue, and on seeds 0 to 7 names 5 of 8 clips on each of the two easier settings and 1 of 8 on the hardest. Given the true jaw opening instead of its own measurement, the same matching names 8, 7 and 4 of 8.

On `12-look-alike` both do no better than chance (1 and 3 of 24, chance 2), because jaw opening alone barely separates look-alike phrases. Matching the whole true mouth shape (opening, rounding, lip lift, tongue and teeth, `solver.posed`) names 18 of 30, against 21 of 30 on `12-one-word`, so the sentence is in the mouth's movement; whether it can be read from the pictures is not shown.

Film a model's saved answers, or redraw the preview:

```
python -m worlds.lipread.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.lipread.film --preview worlds/lipread/preview.gif
```

## Real clips

`Whim/LipReadReal-v0` (`real.py`) shows eight muted cuts of Lena Chang, a U.S. Fish and Wildlife Service biologist, speaking to camera about birds of prey and rodenticides. They come from two public-domain USFWS videos on Wikimedia Commons, both 1920x1080: [How can the use of raptors instead of rodenticides help wildlife?](https://commons.wikimedia.org/wiki/File:How_can_the_use_of_raptors_instead_of_rodenticides_help_wildlife-_(26790078238).webm) (clips 01 to 05) and [How do rodenticides impact wildlife?](https://commons.wikimedia.org/wiki/File:How_do_rodenticides_impact_wildlife-_(40619214472).webm) (clips 06 to 08). The frames sent to the model are 640x360, 12 per second; each cut's sound is kept in `clips/<clip>/audio_key.m4a` as the answer key. She is on camera for every word.

## Photographs

| Animal | Source | Licence |
|---|---|---|
| Cow | [USDA, 20130712-AMS-LSC-0475](https://www.flickr.com/photos/41284017@N08/9303673707) | Public domain |
| Goat | [Philippe Vieux-Jeanton](https://www.flickr.com/photos/11234074@N05/14578862472) | CC0 |
| Alpaca | [rawpixel 6072672](https://www.rawpixel.com/image/6072672/free-public-domain-cc0-photo) | CC0 |
| Cat | [rawpixel 5921892](https://www.rawpixel.com/image/5921892/photo-image-background-face-public-domain) | CC0 |

The pronunciations in `words.txt` are from the [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict), copyright 1993-2015 Carnegie Mellon University, used under its BSD licence.

## Model results

Wins of six seeds a tier. The Claude models ran through Claude Code on a Max plan and the Astra models through Codex on a ChatGPT plan, with every tool off, so compare across the two with care. The saved attempts are in [evals/claude-code](../../evals/claude-code/) and [evals/codex](../../evals/codex/); all regrade to the same score with `replay`.

| Setting | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 | GPT-6 Astra | GPT-6.3 Astra |
|---|---:|---:|---:|---:|---:|---:|
| `4-different` | 1 | 3 | 5 | 4 | 6 | 6 |
| `8-similar` | 0 | 2 | 5 | 6 | 5 | 6 |
| `12-one-word` | 0 | 2 | 1 | 1 | 3 | 6 |
| `12-mumbled` | 0 | 0 | 1 | 1 | 2 | 5 |
| `12-look-alike-clear` | 0 | 0 | 0 | 1 | 3 | 6 |
| `12-look-alike` | 1 | 0 | 0 | 1 | 1 | 4 |

Shown a frozen clip, or another clip of the same animal, GPT-6.3 Astra named 0 of 6 on `12-one-word`, so its wins come from the mouth.

On `12-look-alike` every model but GPT-6.3 Astra is at chance (half a win in six is expected from guessing). Taken one at a time, its two changes cost GPT-6.3 Astra at most one clip: 5 of 6 with the mumbling alone (`12-mumbled`) and 6 of 6 with the look-alike sentences alone (`12-look-alike-clear`). The two together bring it down to 4 of 6.
