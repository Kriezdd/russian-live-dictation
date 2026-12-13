"""Matched RuLS development probe. All individual records stay local."""
import argparse
import hashlib
import json
import random
import time
import wave
from itertools import product
from pathlib import Path

import numpy as np

from asr.align import build_graph, viterbi
from asr.audio import load_audio
from asr.engines import recognize_with_engine
from asr.features import FeatureExtractor
from asr.g2p import g2p_word, normalize_text
from asr.lm import BOS, EOS
from asr.metrics import edit_ops
from asr.model import ASRModel

ROOT = Path("data/ruls-pilot")
MIC = Path("data/microphone/phrases")
MODEL = Path("models/ru-gmm-20h-64-continued")
LM = "models/voxforge-ru/voxforge_ru.lm.bin"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def select(n, groups="ABCD"):
    rng = random.Random(20261213)
    train = read(ROOT / "20h/train.json")
    hashes = {r["sha256"] for r in train}
    sources = {r["source"] for r in train}
    texts = {r["text"] for r in train}
    unseen = [r for r in read(ROOT / "93h/train.json") if r["sha256"] not in hashes
              and r["source"] not in sources and r["text"] not in texts]
    dev = read(ROOT / "validation.json")
    assert not {r["speaker"] for r in train + unseen} & {r["speaker"] for r in dev}
    readers = sorted({r["speaker"] for r in unseen} & {r["speaker"] for r in train})
    for pool in (train, unseen, dev):
        rng.shuffle(pool)
    used, ids, refs = set(), set(), set()

    def take(pool, speaker, length):
        for r in pool:
            if speaker and r["speaker"] != speaker:
                continue
            if len(r["text"].split()) != length or r["text"] in refs or r["source"] in ids:
                continue
            if r["sha256"] in used or (pool is dev and (r["sha256"] in hashes or
                    r["source"] in sources or r["text"] in texts)):
                continue
            used.add(r["sha256"])
            ids.add(r["source"])
            refs.add(r["text"])
            return r
        raise ValueError((speaker, length))

    for i in range(n):
        for speaker in readers:
            length = 5 + i % 9
            for tag, pool, folder in (("A", train, "20h"), ("B", unseen, "93h"), ("C", dev, "")):
                r = take(pool, None if tag == "C" else speaker, length)
                if tag not in groups:
                    continue
                path = ROOT / folder / r["path"]
                with wave.open(str(path)) as w:
                    assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
                    assert hashlib.sha256(w.readframes(w.getnframes())).hexdigest() == r["sha256"]
                yield tag, r["speaker"], path, r["text"]
    if "D" in groups and (MIC / "results.json").exists():
        for row in read(MIC / "results.json")["recordings"]:
            for phrase in row["phrases"]:
                yield "D", "mic", MIC / phrase["wav"], phrase["ref"]


def forced(model, scores, words):
    if not words:
        return None
    am, cfg = model.acoustic, model.decoder_cfg
    best = -np.inf
    variants = [model.lexicon.prons.get(w) or [g2p_word(w)] for w in words]
    for seq in product(*variants):
        graph = build_graph([[am.phone_to_id[p] for p in pron] for pron in seq],
                            am.sil_id, am.trans_self, cfg.sil_prob)
        graph.init_lp[[0, 3]] = np.log([cfg.sil_prob, 1 - cfg.sil_prob])
        graph.final[-3:] = True
        matrix = scores[:, graph.pid].astype(float)
        matrix[-1, -4] += np.log1p(-am.trans_self[graph.pid[-4]])
        best = max(best, viterbi(graph, matrix)[1])
    return float(best) if np.isfinite(best) else None


def evaluate(model, engine, item):
    group, speaker, path, ref = item
    x = load_audio(str(path))
    result = recognize_with_engine(engine, x)
    hyp = result.text
    feats = FeatureExtractor(model.feat_cfg, model.acoustic.cmn_prior).extract(x)
    scores = model.scorer.log_likelihoods(feats)
    values = []
    for text in (ref, hyp):
        words = text.split()
        hist = [BOS, BOS]
        lm = 0.
        for word in words + [EOS]:
            lm += model.lm.logprob(word, hist)
            hist = [hist[-1], word]
        values.append([forced(model, scores, words), lm])
    return dict(group=group, speaker=speaker, file=str(path), ref=ref, hyp=hyp,
                n=len(ref.split()), chars=len(ref), seconds=len(x)/16000, cpu=result.proc_sec,
                oov=sum(w not in model.lexicon for w in ref.split()), frames=len(feats),
                errors=edit_ops(ref.split(), hyp.split()), ce=sum(edit_ops(ref, hyp)),
                scores=values, mean=feats.mean(0).tolist())


def summary(rows):
    def total(k):
        return sum(r[k] for r in rows)
    ops = np.sum([r["errors"] for r in rows], axis=0).tolist()
    pairs = [r for r in rows if not r["oov"] and r["ref"] != r["hyp"]
             and all(v[0] is not None for v in r["scores"])]
    diffs = []
    for r in pairs:
        a, l = np.subtract(*r["scores"])
        diffs.append([a, l, a + 6*l - 10*(r["n"]-len(r["hyp"].split()))])
    return dict(clips=len(rows), words=total("n"), seconds=round(total("seconds"), 2),
                wer=round(sum(ops)/total("n"), 4), cer=round(total("ce")/total("chars"), 4),
                sdi=ops, exact=sum(r["ref"] == r["hyp"] for r in rows),
                oov=round(total("oov")/total("n"), 4), rtf=round(total("cpu")/total("seconds"), 3),
                pairs=len(pairs), ref_wins=(np.array(diffs)>0).sum(0).tolist() if pairs else [],
                fewer=sum(r["n"] > len(r["hyp"].split()) for r in rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-reader", type=int, default=18)
    parser.add_argument("--run", required=True, type=str)
    args = parser.parse_args()
    if not args.run.isalnum():
        parser.error("use alphanumeric run name")
    folder = Path("data/local-audit") / args.run
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    items = list(select(args.per_reader))
    model = ASRModel.load(MODEL, LM)
    engine = model.recognizer()
    rows = []
    for i, item in enumerate(items):
        file = folder / f"{i:04}.json"
        if not file.exists():
            row = evaluate(model, engine, item)
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, ensure_ascii=False), encoding="utf8")
            tmp.replace(file)
        r = read(file)
        assert r["file"] == str(item[2]) and r["ref"] == item[3]
        rows.append(r)
        if i % 12 == 0:
            print(i, round(time.perf_counter()-start, 2), flush=True)
    report = {}
    for tag in sorted({r["group"] for r in rows}):
        group = [r for r in rows if r["group"] == tag]
        report[tag] = summary(group)
        print(tag, report[tag])
        for key in sorted({r["speaker"] for r in group}):
            report[tag + key] = summary([r for r in group if r["speaker"] == key])
        for lo, hi in ((1, 6), (7, 9), (10, 999)):
            part = [r for r in group if lo <= r["n"] <= hi]
            if part:
                report[f"{tag}_{lo}"] = summary(part)
    (folder / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("elapsed", time.perf_counter()-start)


if __name__ == "__main__":
    main()
