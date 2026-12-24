# Bags

Two real designer handbags of the same model, filmed side by side. Say which is the counterfeit.

Six pairs cut from @foreignobjects' "can you spot the fake" TikTok clips, the two bags in matching close-ups, with captions, labels and the presenter cropped away and the sound removed. The model gets 2 frames per second and answers `left` or `right`, the side the counterfeit is on. Each pair is asked twice, as filmed and with the two bags swapped, so always naming one side gets half. The answers are the seller's own follow-up videos. The footage is not in this repository and is not licensed for reuse; the frames each request sent are saved with the attempts.

`python -m worlds.bench.bagsreal FRAMES MODEL` runs it; the attempts and what each request sent are in [evals/bagsreal](../../evals/bagsreal/).

| | GPT-6.3 Astra | Fable 5.2 | GPT-6.1 Terra | GPT-6.3 Astra, no pictures |
|---|---:|---:|---:|---:|
| Right, of 12 | 11 | 12 | 12 | 6 |

All ran on subscriptions with every tool off, one run each. GPT-6.3's miss was the first Speedy pair as filmed. With the pictures taken away ([evals/blind](../../evals/blind/)) it said `right` all 12 times, which is chance.

Six pairs is a small set, and the clips are public, so a model may have seen them.

An earlier version of this environment drew an invented brand's bags with code. It was removed in favour of the real pairs.
