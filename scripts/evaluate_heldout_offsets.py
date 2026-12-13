"""Evaluate frozen models on unused RuLS test clips from held-out speakers."""
from scripts.confirm_ruls_decoder import DATA, LM, clips
from scripts.triphone_inventory import MODEL, OUT
from asr.engines import create_engine, recognize_with_engine
from asr.g2p import normalize_text, tokens_pronounceable
from asr.metrics import cer, edit_ops
from collections import Counter
import hashlib
import io
import json
import wave

import numpy as np
import pyarrow.parquet as pq


def recordings():
    seen_text, seen_hash, seen_source, trained = set(), set(), set(), set()
    for split in ("train", "speaker-comparison/train", "20h/train", "validation", "test"):
        for row in json.loads((DATA / f"{split}.json").read_text(encoding="utf8")):
            seen_source.add(row["source"])
            seen_hash.add(row["sha256"])
            seen_text.add(" ".join(normalize_text(row["text"])))
            if split != "test":
                trained.add(row["speaker"])
    for ref, _, source, pcm in clips():
        seen_source.add(source)
        seen_text.add(ref)
        seen_hash.add(hashlib.sha256(pcm.tobytes()).hexdigest())
    parquet = pq.ParquetFile(DATA / "cache/test-00000-of-00001.parquet")
    selected = []
    for batch in parquet.iter_batches(batch_size=32, columns=["audio_filepath", "text", "audio"]):
        for row in batch.to_pylist():
            source = row["audio_filepath"]
            reader = source.split("/")[1]
            words = normalize_text(row["text"])
            ref = " ".join(words)
            if reader in trained or source in seen_source or ref in seen_text or not tokens_pronounceable(words) or not words:
                continue
            with wave.open(io.BytesIO(row["audio"]["bytes"])) as wav:
                assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000,1,2)
                pcm = wav.readframes(wav.getnframes())
            digest = hashlib.sha256(pcm).hexdigest()
            if digest in seen_hash:
                continue
            seen_hash.add(digest)
            seen_source.add(source)
            seen_text.add(ref)
            selected.append((reader, source, ref, digest, np.frombuffer(pcm, dtype="<i2")))
    return selected


def metrics(rows, mode):
    refs = [r["ref"] for r in rows]
    hyps = [r[mode] for r in rows]
    errors = sum(sum(edit_ops(r.split(), h.split())) for r,h in zip(refs,hyps))
    words = sum(len(r.split()) for r in refs)
    seconds = sum(r["seconds"] for r in rows)
    return dict(clips=len(rows), seconds=seconds, errors=errors, words=words,
                cer=cer(refs, hyps), wer=errors/words, rtf=sum(r[mode+"_sec"] for r in rows)/seconds)


def main():
    selected = recordings()
    readers = sorted({r[0] for r in selected})
    print(Counter(r[0] for r in selected), flush=True)
    rows = [dict(reader=r, source=s, ref=t, sha256=d, seconds=len(x)/16000)
            for r,s,t,d,x in selected]
    for mode in ("mono", "tri"):
        offsets = OUT / "responsibility-offsets.npz" if mode == "tri" else None
        engine = create_engine("asr", MODEL, lm_bin=LM, context_offsets=offsets)
        engine.model.scorer
        for row, recording in zip(rows, selected):
            result = recognize_with_engine(engine, recording[-1])
            row[mode] = result.text
            row[mode+"_sec"] = result.proc_sec
        print(mode, metrics(rows, mode), flush=True)
        del engine
    report = {}
    for reader in [*readers, "all"]:
        group = [r for r in rows if reader == "all" or r["reader"] == reader]
        report[reader] = {mode: metrics(group, mode) for mode in ("mono","tri")}
    for filename, values in (("heldout-clips",rows), ("heldout-metrics",report)):
        (OUT / f"{filename}.json").write_text(json.dumps(values, ensure_ascii=False, indent=2,
                                             allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
