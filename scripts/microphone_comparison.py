"""Collect transcribed microphone utterances and compare frozen streaming models."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from asr.audio import load_audio, write_wav
from asr.engines import create_engine, recognize_with_engine
from asr.g2p import normalize_text
from scripts.evaluate_heldout_offsets import LM, MODEL, OUT, metrics

DEFAULT = Path("data/microphone")


def save_json(path, value):
    tmp = path.with_suffix(".tmp-" + uuid4().hex)
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def collect(root, speaker, device):
    import sounddevice as sd
    if not speaker.strip():
        raise ValueError("Введите код диктора")
    root.mkdir(parents=True, exist_ok=True)
    device = int(device) if device and device.isdigit() else device
    rate = int(sd.query_devices(device, "input")["default_samplerate"])
    while input("Enter — начать запись, q — закончить: ").strip().lower() != "q":
        chunks = []
        warnings = []

        def receive(data, frames, time, status):
            if status:
                warnings.append(str(status))
            chunks.append(data[:, 0].copy())

        with sd.InputStream(device=device, samplerate=rate, channels=1, dtype="float32", callback=receive):
            input("Говорите. После фразы нажмите Enter: ")
        if not chunks or warnings:
            print("Запись прервана, повторите фразу.", warnings)
            continue
        samples = np.concatenate(chunks)
        if not np.any(samples):
            print("Записана тишина. Проверьте микрофон.")
            continue
        path = root / (uuid4().hex + ".wav")
        write_wav(str(path), samples, rate)
        item = dict(speaker=speaker.strip(), wav=path.name, reference="")
        save_json(path.with_suffix(".json"), item)
        print("Запись сохранена:", path)
        if input("Прослушать? [д/Enter]: ").lower().startswith("д"):
            sd.play(samples, rate)
            sd.wait()
        ref = input("Сказанные слова (Enter — расшифровать позже): ").strip()
        if normalize_text(ref):
            item["reference"] = ref
            save_json(path.with_suffix(".json"), item)
            print("Расшифровка сохранена.")


def evaluate(root):
    rows = []
    inputs = []
    seen = set()
    for path in sorted(root.glob("*.json")):
        if path.name == "comparison.json":
            continue
        item = json.loads(path.read_text(encoding="utf8"))
        wav = (root / item["wav"]).resolve()
        ref = " ".join(normalize_text(item["reference"]))
        speaker = item["speaker"].strip()
        if not ref:
            print("Ожидает расшифровки:", wav.name)
            continue
        if not speaker or wav in seen:
            raise ValueError(f"Проверьте эталон, диктора и уникальность WAV: {path}")
        seen.add(wav)
        audio = load_audio(str(wav), 16000)
        if not audio.size or not np.isfinite(audio).all():
            raise ValueError(wav)
        inputs.append(audio)
        rows.append(dict(reader=speaker, wav=item["wav"], ref=ref, seconds=len(audio)/16000))
    if not rows:
        raise SystemExit("Нет записей с готовыми расшифровками.")
    for mode in ("mono", "tri"):
        offsets = OUT / "responsibility-offsets.npz" if mode == "tri" else None
        engine = create_engine("asr", MODEL, lm_bin=LM, context_offsets=offsets)
        engine.model.scorer
        for row, audio in zip(rows, inputs):
            result = recognize_with_engine(engine, audio, chunk_ms=100)
            row[mode] = " ".join(normalize_text(result.text))
            row[mode + "_sec"] = result.proc_sec
        del engine

    def summary(group):
        return {mode: dict(metrics(group, mode), exact=sum(r[mode] == r["ref"] for r in group))
                for mode in ("mono", "tri")}

    speakers = sorted({r["reader"] for r in rows})
    report = dict(by_speaker={s: summary([r for r in rows if r["reader"] == s]) for s in speakers},
                  overall=summary(rows))
    save_json(root / "comparison.json", dict(**report, utterances=rows))
    for label, group in [*report["by_speaker"].items(), ("Итого", report["overall"])]:
        for mode, m in group.items():
            print(f"{label} {mode}: CER {m['cer']:.2%}, WER {m['wer']:.2%}, RTF {m['rtf']:.3f}, "
                  f"точно {m['exact']}/{m['clips']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT)
    commands = parser.add_subparsers(dest="action", required=True)
    record = commands.add_parser("record")
    record.add_argument("--speaker", required=True)
    record.add_argument("--device")
    commands.add_parser("evaluate")
    args = parser.parse_args()
    if args.action == "record":
        collect(args.dir, args.speaker, args.device)
    else:
        evaluate(args.dir)
