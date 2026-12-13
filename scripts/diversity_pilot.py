"""Balanced speaker selection from a RuLS-style JSON manifest and staged training."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import time
import wave

from asr.acoustic import AcousticModel
from asr.config import TrainConfig
from asr.g2p import all_phones, g2p_word, normalize_text, tokens_pronounceable
from asr.train import train_acoustic
from scripts.generalization import ROOT, MODEL, read


def choose(manifest, seconds, voices, cap, excluded):
    pools = defaultdict(list)
    seen, sources, texts = set(), set(), set()
    held = set()
    for r in excluded:
        seen.add(r["sha256"])
        sources.add(r["source"])
        texts.add(tuple(normalize_text(r["text"])))
        held.add(r["speaker"])
    for r in read(manifest):
        tokens = tuple(normalize_text(r["text"]))
        if (not r["speaker"] or r["speaker"] in held or not .3 <= r["seconds"] <= 30
                or not tokens or not tokens_pronounceable(tokens) or tokens in texts
                or r["sha256"] in seen or r["source"] in sources):
            continue
        pools[r["speaker"]].append(r)
    if len(pools) < voices:
        raise ValueError(f"Only {len(pools)} train speakers available, requested {voices}")
    rng = random.Random(20261213)
    for pool in pools.values():
        rng.shuffle(pool)
    chosen = []
    used = Counter()
    total = 0
    while total < seconds-1 and pools:
        speaker = min(pools, key=lambda s: (used[s], s))
        r = pools[speaker].pop()
        if not pools[speaker]:
            del pools[speaker]
        tokens = tuple(normalize_text(r["text"]))
        if tokens in texts or r["source"] in sources or r["sha256"] in seen:
            continue
        if used[speaker]+r["seconds"] > cap or total+r["seconds"] > seconds+1:
            continue
        path = (manifest.parent / r["path"]).resolve()
        with wave.open(str(path)) as f:
            if (f.getframerate(), f.getsampwidth(), f.getnchannels()) != (16000, 2, 1):
                raise ValueError(path)
            pcm = f.readframes(f.getnframes())
        duration = len(pcm)/32000
        if abs(duration-r["seconds"]) > .001 or hashlib.sha256(pcm).hexdigest() != r["sha256"]:
            raise ValueError(path)
        seen.add(r["sha256"])
        sources.add(r["source"])
        texts.add(tokens)
        chosen.append(dict(r, text=" ".join(tokens), path=str(path)))
        total += duration
        used[speaker] += duration
    if len(used) < voices or abs(total-seconds)>1 or max(used.values()) > cap:
        raise ValueError(f"Infeasible balance: {len(used)} readers and {total:.2f}s")
    rng.shuffle(chosen)
    return chosen, used


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT/"20h/train.json")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    target = 72000 if args.full else 300
    rows, used = choose(args.manifest, target, 20 if args.full else 5,
                        3615 if args.full else 65,
                        read(ROOT/"validation.json")+read(ROOT/"test.json"))
    print(len(rows), sum(used.values()), len(used), min(used.values()), max(used.values()), flush=True)
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()
    out = Path("data/local-audit") / ("balanced-"+hashlib.sha256(payload).hexdigest()[:16])
    out.mkdir(exist_ok=True, parents=True)
    (out/"train.json").write_bytes(payload)
    if args.prepare_only:
        return
    if shutil.disk_usage(out).free < 2**30 + target*16000:
        raise OSError("Insufficient space for feature cache and checkpoints")
    items = [(r["path"], [g2p_word(w) for w in r["text"].split()]) for r in rows]
    cfg = AcousticModel.load(MODEL/"acoustic.npz").feat_cfg
    schedule = [(1,4), (2,3), (4,3), (8,3), (16,3), (32,5), (64,5)] if args.full else [(1,2),(2,1)]
    model = None
    with (out/"run.log").open("a", encoding="utf8") as log:
        def record(message):
            print(message, file=log, flush=True)
            print(message, flush=True)
        for mix, count in schedule:
            checkpoint = out / f"stage-{mix}-{count}.npz"
            if checkpoint.exists():
                model = AcousticModel.load(checkpoint)
                continue
            done = 0
            for i in range(count-1, 0, -1):
                saved = out/f"iter-{mix}-{i}.npz"
                if saved.exists():
                    model = AcousticModel.load(saved)
                    done = i
                    record(f"resume {mix} after {done}")
                    break

            def save_iteration(current, iteration):
                index = done+iteration
                dest = out/f"iter-{mix}-{index}.npz" if index < count else checkpoint
                part = out/"partial.npz"
                current.save(part)
                part.replace(dest)

            tmp = out/"training.npz"
            start = time.perf_counter()
            model = train_acoustic(items, all_phones(), cfg, TrainConfig(mixtures=[mix],
                                   iters=[count-done], n_jobs=6 if args.full else 1),
                                   str(out/"cache"), str(tmp), reuse_feats=True,
                                   initial=model, log=record, on_iteration=save_iteration)
            tmp.replace(checkpoint)
            record(f"stage {mix}: {time.perf_counter()-start:.2f} s")
    shutil.copyfile(checkpoint, out/"acoustic.npz")
    for name in ("lexicon.txt", "config.json"):
        shutil.copyfile(MODEL/name, out/name)
    print(out, sum(f.stat().st_size for f in out.rglob("*") if f.is_file()))


if __name__ == "__main__":
    main()
