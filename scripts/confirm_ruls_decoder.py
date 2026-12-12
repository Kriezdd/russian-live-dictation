"""Confirm the validation-selected setting on previously unused RuLS test clips."""
import hashlib
import io
import json
import os
import random
import wave
from collections import Counter, defaultdict
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pyarrow.parquet as pq

from asr.engines import create_engine, recognize_with_engine
from asr.g2p import normalize_text, tokens_pronounceable
from asr.metrics import cer, edit_ops
from scripts.compare_ruls_decoder import DATA, OUT, MODEL, LM


def clips():
    used_hashes, used_text, held_out_readers = set(), set(), set()
    for split in ("train", "speaker-comparison/train", "validation", "test"):
        rows = json.loads((DATA / f"{split}.json").read_text(encoding="utf8"))
        used_hashes.update(r["sha256"] for r in rows)
        used_text.update(" ".join(normalize_text(r["text"])) for r in rows)
        if split != "test":
            held_out_readers.update(r["speaker"] for r in rows)
    parquet = pq.ParquetFile(DATA / "cache/test-00000-of-00001.parquet")
    grouped = defaultdict(list)
    for index, row in enumerate(parquet.read(columns=["audio_filepath","text"]).to_pylist()):
        reader = row["audio_filepath"].split("/")[1]
        words = normalize_text(row["text"])
        assert reader not in held_out_readers
        ref = " ".join(words)
        if ref not in used_text and words and tokens_pronounceable(words):
            grouped[reader].append((index,ref,reader,row["audio_filepath"]))
            used_text.add(ref)
    rng = random.Random(4201)
    selected = {item[0]:item[1:] for reader in sorted(grouped)
                for item in rng.sample(grouped[reader],min(25,len(grouped[reader])))}
    audio = []
    offset = 0
    for batch in parquet.iter_batches(batch_size=16,columns=["audio"]):
        for j in range(batch.num_rows):
            if offset+j not in selected:
                continue
            with wave.open(io.BytesIO(batch.column(0)[j].as_py()["bytes"])) as wav:
                assert (wav.getframerate(),wav.getnchannels(),wav.getsampwidth()) == (16000,1,2)
                pcm = wav.readframes(wav.getnframes())
            digest = hashlib.sha256(pcm).hexdigest()
            if digest in used_hashes:
                continue
            used_hashes.add(digest)
            audio.append((*selected[offset+j],np.frombuffer(pcm,dtype="<i2")))
        offset += batch.num_rows
    return audio


def main():
    rows = json.loads((OUT/"results.json").read_text(encoding="utf8"))
    best = min(rows,key=lambda r:(r["cer"],r["wer"],r["insertions"]))
    pairs = list(dict.fromkeys([(10,0),(best["weight"],best["penalty"])]))
    recordings = clips()
    stats = []
    for w,p in pairs:
        engine = create_engine("asr",MODEL,dict(lm_scale=w,word_penalty=p),lm_bin=LM)
        refs,hyps = [],[]
        totals = np.zeros(3,dtype=int)
        with (OUT/f"fresh-test-w{w}_p{p}.tsv").open("w",encoding="utf8") as f:
            for ref,reader,source,audio in recordings:
                hyp = recognize_with_engine(engine,audio).text
                refs.append(ref)
                hyps.append(hyp)
                totals += edit_ops(ref.split(),hyp.split())
                print(reader,source,ref,hyp,sep="\t",file=f)
        stats.append(dict(weight=w, penalty=p,cer=cer(refs,hyps),
                          wer=totals.sum().item()/sum(len(x.split()) for x in refs),
                          substitutions=int(totals[0]),deletions=int(totals[1]),insertions=int(totals[2])))
        print(stats[-1],flush=True)
    report = dict(clips=len(recordings),readers=dict(Counter(row[1] for row in recordings)),results=stats)
    (OUT/"fresh-test.json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
