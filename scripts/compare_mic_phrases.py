"""Compare continuous and pause-split recognition on identical microphone samples."""
from scripts.microphone_comparison import DEFAULT, MODEL, LM, OUT, metrics, save_json
from asr.audio import load_audio, write_wav
from asr.engines import create_engine, recognize_with_engine
from asr.g2p import normalize_text
import json
import numpy as np


def main():
    folder = DEFAULT / "phrases"
    recordings = []
    for plan in sorted(folder.glob("*.json")):
        if plan.name == "results.json":
            continue
        split = json.loads(plan.read_text(encoding="utf8"))
        item = json.loads((DEFAULT / plan.name).read_text(encoding="utf8"))
        audio = load_audio(str(DEFAULT / item["wav"]), 16000)
        cuts = [0, *(round(t * 16000) for t in split["cuts"]), len(audio)]
        refs = [" ".join(normalize_text(t)) for t in split["refs"]]
        ref = " ".join(normalize_text(item["reference"]))
        if " ".join(refs) != ref or min(np.diff(cuts)) <= 0:
            raise ValueError(plan)
        phrases = []
        for i, (start, end, text) in enumerate(zip(cuts[:-1], cuts[1:], refs, strict=True)):
            wav = f"{plan.stem}-{i+1:02}.wav"
            write_wav(str(folder / wav), audio[start:end])
            phrases.append(dict(wav=wav, ref=text, start=start, end=end))
        recordings.append((audio, dict(wav=item["wav"], ref=ref, seconds=len(audio)/16000,
                                       phrases=phrases)))
    if not recordings:
        raise ValueError("No phrase annotations")
    for mode in ("mono", "tri"):
        offsets = OUT / "responsibility-offsets.npz" if mode == "tri" else None
        engine = create_engine("asr", MODEL, lm_bin=LM, context_offsets=offsets)
        engine.model.scorer
        for audio, row in recordings:
            result = recognize_with_engine(engine, audio)
            row[mode] = result.text
            row[mode+"_sec"] = result.proc_sec
            for phrase in row["phrases"]:
                result = recognize_with_engine(engine, audio[phrase["start"]:phrase["end"]])
                phrase[mode] = result.text
                phrase[mode+"_sec"] = result.proc_sec
            row[mode+"_split"] = " ".join(p[mode] for p in row["phrases"] if p[mode])
            row[mode+"_split_sec"] = sum(p[mode+"_sec"] for p in row["phrases"])
        del engine
    rows = [row for _, row in recordings]
    summary = {key: metrics(rows, key) for key in ("mono","mono_split","tri","tri_split")}
    save_json(folder / "results.json", dict(summary=summary, recordings=rows))
    print(summary)


if __name__ == "__main__":
    main()
