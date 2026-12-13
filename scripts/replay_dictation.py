"""Whole recording vs automatic VAD on the same signal. Output aggregates only."""
import argparse
import time
from pathlib import Path

import numpy as np

from asr.audio import load_audio
from asr.endpoint import Segmenter
from asr.engines import recognize_with_engine
from asr.g2p import normalize_text
from asr.metrics import edit_ops, cer, wer
from asr.model import ASRModel
from scripts.generalization import LM, MODEL, read


def replay(engine, signal):
    seg = Segmenter(silero_vad=True, vad_gain_db=6, rumble_guard=True, short_tail_ms=320)
    completed, partials = [], []
    first = None
    started = time.perf_counter()
    for pos in range(0, len(signal), 1600):
        block = signal[pos:pos+1600]
        events = seg.push(block)
        if pos + len(block) == len(signal):
            events.extend(seg.flush())
        for kind, samples in events:
            if kind == "start":
                engine.reset()
                first = None
                start = pos+len(block)-len(samples)
            if kind == "end":
                completed.append(engine.finalize().text)
                partials.append(first)
            else:
                engine.accept_waveform(samples)
        if seg.in_speech and first is None and engine.partial():
            first = (pos+len(block)-start)/16000
    return " ".join(filter(None, completed)), time.perf_counter()-started, partials


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=Path("data/microphone"))
    args = parser.parse_args()
    rows = []
    for path in sorted(args.dir.glob("*.json")):
        if path.name == "comparison.json":
            continue
        item = read(path)
        ref = " ".join(normalize_text(item["reference"]))
        if ref:
            rows.append((ref, load_audio(str(args.dir/item["wav"]))))
    if not rows:
        raise ValueError("No annotated recordings")
    model = ASRModel.load(MODEL, LM)
    engine = model.recognizer()
    model.scorer
    refs = [r for r, _ in rows]
    plan = args.dir / "phrases/results.json"
    if plan.exists():
        texts, old, split = [], [], []
        for row in read(plan)["recordings"]:
            signal = load_audio(str(args.dir/row["wav"]))
            for part in row["phrases"]:
                result = recognize_with_engine(engine, signal[part["start"]:part["end"]])
                texts.append(part["ref"])
                old.append(part["mono"])
                split.append(result.text)
        print("original PCM cuts, WER CER SDI, changed", wer(texts, split), cer(texts, split),
              np.sum([edit_ops(r.split(), h.split()) for r,h in zip(texts, split)], axis=0),
              sum(a != b for a,b in zip(old, split)))
    for mode in ("whole", "vad"):
        hyps, partials = [], []
        seconds = 0
        for _, signal in rows:
            if mode == "whole":
                result = recognize_with_engine(engine, signal)
                text, elapsed = result.text, result.proc_sec
            else:
                text, elapsed, times = replay(engine, signal)
                partials.extend(times)
            seconds += elapsed
            hyps.append(text)
        print(mode, "WER CER SDI exact RTF", wer(refs, hyps), cer(refs, hyps),
              np.sum([edit_ops(r.split(), h.split()) for r,h in zip(refs, hyps)], axis=0),
              sum(r == h for r,h in zip(refs, hyps)), seconds*16000/sum(len(x) for _,x in rows))
        if partials:
            print("segments, first partial (audio seconds from buffered start)", len(partials), partials)
    print("synthetic zero signal 10 s, segments", len(replay(engine, np.zeros(160000, "f"))[2]))


if __name__ == "__main__":
    main()
