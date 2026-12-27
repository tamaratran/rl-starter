# PenRead

A real camera films a hand writing one word on paper with a pen that leaves no ink. The model gets
the clip's frames in order, 12 per second at 270x480, without sound, and names the word. Only the
exact word wins.

    env = gym.make("Whim/PenRead-v0")
    video, info = env.reset(seed=4)      # the seed picks the clip
    *_, verdict = env.step("always")

## Clips

The 12 clips in `clips/` are from the `Live_Words` part of the
[Unwritten Benchmark](https://huggingface.co/datasets/RiRi-y/unwritten-benchmark) (MIT licence):
four printed words, four cursive, and four retraced (each stroke gone over twice). They are the
dataset's muted files, scaled from 1080x1920 to 360x640, with no other change; `clips/clips.json`
lists each one's word, style and source file. The whole pen and hand are in view, tip included.

All 12 are one hand, one pen and one desk, and the words are common five- and six-letter ones.
