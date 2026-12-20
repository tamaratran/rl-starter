"""Record every voice saying every sentence into voices.npz. Run once, outside the package:

pip install piper-tts
curl -LO https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx
curl -LO https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx.json
python -m worlds.voicelie.build en_US-libritts_r-medium.onnx
"""

import sys
from pathlib import Path

import numpy as np

from . import RATE, SENTENCES, VOICES


def main(model):
    from piper import PiperVoice, SynthesisConfig

    voice = PiperVoice.load(model)
    clips = []
    for speaker in VOICES:
        for sentence in SENTENCES:
            setting = SynthesisConfig(speaker_id=speaker)
            chunks = voice.synthesize(sentence, setting)
            audio = np.concatenate([chunk.audio_float_array for chunk in chunks])
            # Resample to the telephone bank's rate and trim the silence either side.
            was = voice.config.sample_rate
            spectrum = np.fft.rfft(audio)
            count = int(len(audio) * RATE / was)
            audio = np.fft.irfft(spectrum[: count // 2 + 1], count) * count / len(audio)
            loud = np.flatnonzero(np.abs(audio) > 0.02 * np.abs(audio).max())
            audio = audio[max(loud[0] - 400, 0) : loud[-1] + 800]
            clips.append(audio / np.abs(audio).max() * 0.95)
    audio = np.concatenate(clips)
    level = np.sign(audio) * np.log1p(255 * np.abs(audio)) / np.log(256)
    coded = np.round((level + 1) * 127.5).astype(np.uint8)
    ends = np.cumsum([len(each) for each in clips])
    path = Path(__file__).with_name("voices.npz")
    np.savez_compressed(path, coded=coded, ends=ends)
    print(
        f"{len(clips)} clips, {len(audio) / RATE:.0f} s, {path.stat().st_size / 1e6:.1f} MB"
    )


if __name__ == "__main__":
    main(sys.argv[1])
