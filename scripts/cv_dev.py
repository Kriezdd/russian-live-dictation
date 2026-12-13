"""Held-out Common Voice 21 readings. No adaptation or training on these transcripts."""
from collections import defaultdict
import hashlib
from pathlib import Path
import random
import tarfile
import numpy as np

from asr.g2p import normalize_text, tokens_pronounceable
from scripts.cv21 import DATA, URL, decode, obtain, rows
from scripts.generalization import ROOT, read


def inputs():
    archive = DATA/"dev.tar"
    obtain(URL+"audio/ru/dev/ru_dev_0.tar?download=true",archive,
           "232b69947d74198731a0aa7b9682845955125f5baea3a5033b750fbba7a95156")
    train = read(DATA/"train-72000.json")
    seen = {r["sha256"] for r in train}
    excluded = {tuple(normalize_text(r["text"])) for r in train+read(ROOT/"20h/train.json")}
    train_ids = {r["client_id"] for r in rows("train")}
    pools = defaultdict(list)
    for r in rows("dev"):
        reader = r["client_id"]
        if reader in train_ids:
            raise ValueError("Reader leak")
        text = tuple(normalize_text(r["sentence"]))
        if (reader and int(r["up_votes"])>=2 and not int(r["down_votes"])
                and text not in excluded and 5 <= len(text) <= 13 and tokens_pronounceable(text)):
            pools[reader].append((r["path"], " ".join(text)))
            excluded.add(text)
    rng = random.Random(20261213)
    readers = rng.sample(sorted(s for s, pool in pools.items() if len(pool)>=6),12)
    with tarfile.open(archive, "r:") as tar:
        index = {Path(e.name).name:e for e in tar if e.isfile()}
        for n, reader in enumerate(readers):
            rng.shuffle(pools[reader])
            emitted = 0
            for name, ref in pools[reader]:
                pcm = decode(tar.extractfile(index[name]).read())
                if pcm is None:
                    continue
                digest = hashlib.sha256(pcm).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                yield f"dev{n+1:02}", ref, np.frombuffer(pcm,dtype="<i2").astype("f")/32768.
                emitted += 1
                if emitted == 4:
                    break
            if emitted != 4:
                raise ValueError("Insufficient valid audio")


def evaluate(model):
    from asr.model import ASRModel
    from asr.engines import recognize_with_engine
    from scripts.generalization import LM
    from scripts.order_report import metrics
    import json
    import time
    start = time.perf_counter()
    path = Path(model)
    engine = ASRModel.load(path, LM).recognizer()
    results = []
    for speaker, text, signal in inputs():
        out = recognize_with_engine(engine, signal)
        results.append(dict(reader=speaker,ref=text,base=out.text,base_sec=out.proc_sec,
                            seconds=out.audio_sec,digest=hashlib.sha256(signal.tobytes()).hexdigest()))
        if len(results)%4 == 0:
            print(len(results),round(time.perf_counter()-start,2),flush=True)
    groups = {"all":results}
    for speaker in sorted(set(r["reader"] for r in results)):
        groups[speaker] = [r for r in results if r["reader"] == speaker]
    report = {k:metrics(v,engine.model.lexicon,("base",)) for k,v in groups.items()}
    print(report["all"])
    target = DATA/(path.name+"-results.json")
    target.write_text(json.dumps(dict(report=report,rows=results),ensure_ascii=False),encoding="utf8")


if __name__ == "__main__":
    import argparse
    from scripts.generalization import MODEL
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",type=Path,default=MODEL)
    evaluate(parser.parse_args().model)
