"""Replay short live segments with identical onset and different trailing pauses."""
import argparse
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from asr.audio import load_audio
from asr.endpoint import Segmenter
from asr.engines import create_engine


def segments(wave):
    seg = Segmenter(silero_vad=True, vad_gain_db=6, rumble_guard=True)
    for i in range(0, len(wave), seg.fl):
        for event, samples in seg.push(wave[i:i+seg.fl]):
            if event == "start":
                start = i + seg.fl - len(samples)
                blocks = [samples]
            elif event == "audio":
                blocks.append(samples)
            elif event == "end" and len(blocks) > seg.end_frames:
                if i + seg.fl - start <= seg.sr * 1.5:
                    yield start / seg.sr, blocks, seg.end_frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wav")
    parser.add_argument("--model", default="models/ru-gmm-20h-32-variants")
    args = parser.parse_args()
    engine = create_engine("asr", args.model, lm_bin="models/voxforge-ru/voxforge_ru.lm.bin")
    print("start_s\t800ms\t480ms\t320ms\t160ms")
    for start, blocks, tail in segments(load_audio(args.wav, 16000)):
        answers = []
        for keep in (25, 15, 10, 5):
            engine.reset()
            for block in blocks[:len(blocks)-tail+keep]:
                engine.accept_waveform(block)
            answers.append(engine.finalize().text)
        print(f"{start:.3f}", *answers, sep="\t")


if __name__ == "__main__":
    main()
