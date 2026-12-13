"""Prepare Russian Common Voice 21 train only. No person-level data leaves local storage."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import tarfile
import time
import wave

import numpy as np

from asr.audio import resample
from asr.g2p import normalize_text, tokens_pronounceable
from scripts.fetch_order_dev import obtain
from scripts.generalization import ROOT, read

DATA = ROOT.parent/"local-audit/cv21"
URL = "https://huggingface.co/datasets/fsicoli/common_voice_21_0/resolve/6516e5e8eef5f4dee99f431f502959ac78821909/"
HASHES = {
    "train":"ed180df7ff6d2646389faf57e03424abf3b8dfff4166174c2eba4a5948eb41da",
    "dev":"fbaf26d5459ca7cd5f8336ddc1f66ec22694d2ac67e2a9eba377fe7f596d6095",
    "test":"72039588f301dec4f0bf8b50c912d89e052a5e66be66b77ae39f05f2c07335d6",
    "clip_durations":"35d3a774f1658338f411822ec4b9552d03e69d8d9a7b7c4dd3619fe2d5657bb7",
}


def rows(tag):
    path = DATA/(tag+".tsv")
    obtain(URL+"transcript/ru/"+path.name, path, HASHES[tag])
    with path.open(encoding="utf8") as f:
        yield from csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)


def candidates():
    duration = {r["clip"]:int(r["duration[ms]"])/1000 for r in rows("clip_durations")}
    held_ids, held_files, texts, pcm = set(), set(), set(), set()
    for tag in ("validation","test"):
        for r in read(ROOT/(tag+".json")):
            texts.add(tuple(normalize_text(r["text"])))
            pcm.add(r["sha256"])
    for tag in ("dev","test"):
        for r in rows(tag):
            held_ids.add(r["client_id"])
            held_files.add(r["path"])
            texts.add(tuple(normalize_text(r["sentence"])))
    pools = defaultdict(list)
    for r in rows("train"):
        name = r["path"]
        speaker = r["client_id"]
        if speaker in held_ids or name in held_files:
            raise ValueError("Overlapping Common Voice splits")
        words = tuple(normalize_text(r["sentence"]))
        seconds = duration.get(name,0.)
        if (not speaker or int(r["down_votes"]) or int(r["up_votes"]) < 2 or not words
                or not tokens_pronounceable(words) or not .5 <= seconds <= 20 or words in texts):
            continue
        texts.add(words)
        key = "cv21-"+hashlib.sha256(speaker.encode()).hexdigest()[:20]
        pools[key].append((name," ".join(words),seconds))
    rng = random.Random(20261213)
    for items in pools.values():
        rng.shuffle(items)
    return pools, pcm


def decode(blob):
    import soundfile as sf
    signal, sr = sf.read(io.BytesIO(blob),dtype="float32",always_2d=True)
    if not len(signal) or not np.isfinite(signal).all():
        raise ValueError("Invalid audio")
    x = resample(signal.mean(axis=1),sr,16000)
    if np.max(abs(x)) < .001 or np.mean(abs(x)>=1) > .01:
        return None
    return np.clip(np.rint(x*32768), -32768,32767).astype("<i2").tobytes()


def prepare(archive, target):
    start = time.perf_counter()
    pools, seen = candidates()
    print("available", len(pools),sum(len(p) for p in pools.values()),
          sum(s for p in pools.values() for _,_,s in p)/3600,flush=True)
    folder = DATA/"pcm"
    folder.mkdir(parents=True,exist_ok=True)
    used = Counter()
    chosen = []
    total = 0.
    rejected = Counter()
    with tarfile.open(archive,"r:") as tar:
        index = {}
        for entry in tar:
            if entry.isfile() and entry.name.endswith(".mp3"):
                key = Path(entry.name).name
                if key in index or entry.size > 10_000_000:
                    raise ValueError("Unexpected archive member")
                index[key] = entry
        print("archive",len(index),flush=True)
        while pools and total < target-1:
            reader = min(pools,key=lambda s:(used[s],s))
            name,text,seconds = pools[reader].pop()
            if not pools[reader]:
                del pools[reader]
            if total+seconds > target+1.1 or used[reader]+seconds > 3600:
                continue
            dest = folder/(hashlib.sha256(name.encode()).hexdigest()+".wav")
            if dest.exists():
                with wave.open(str(dest)) as f:
                    if (f.getframerate(),f.getsampwidth(),f.getnchannels()) != (16000,2,1):
                        raise ValueError(dest)
                    pcm = f.readframes(f.getnframes())
            else:
                pcm = decode(tar.extractfile(index[name]).read())
                if pcm is None:
                    rejected["level"] += 1
                    continue
            real = len(pcm)/32000
            key = hashlib.sha256(pcm).hexdigest()
            if key in seen:
                rejected["duplicate"] += 1
                continue
            if abs(real-seconds) > .15 or real+total > target+1 or used[reader]+real>3600:
                rejected["duration"] += 1
                continue
            if not dest.exists():
                tmp = dest.with_suffix(".tmp")
                with wave.open(str(tmp),"wb") as out:
                    out.setparams((1,2,16000,0,"NONE","not compressed"))
                    out.writeframes(pcm)
                tmp.replace(dest)
            seen.add(key)
            chosen.append(dict(speaker=reader,source="cv21/"+name,text=text,seconds=real,
                               sha256=key,path=dest.relative_to(DATA).as_posix()))
            total += real
            used[reader] += real
            if len(chosen)%1000 == 0:
                print(len(chosen),round(total,2),round(time.perf_counter()-start,2),flush=True)
    if abs(total-target)>1 or len(used)<20:
        raise ValueError((total,len(used)))
    path = DATA/f"train-{target}.json"
    path.write_text(json.dumps(chosen,ensure_ascii=False),encoding="utf8")
    print(path,len(chosen),len(used),total,min(used.values()),max(used.values()),rejected,
          time.perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    archive = DATA/"train.tar"
    obtain(URL+"audio/ru/train/ru_train_0.tar?download=true", archive,
           "451705bb71838609069f59d8916fcbf47d1ba00462b94755a151fab63599899b")
    prepare(archive, 72000 if args.full else 300)
