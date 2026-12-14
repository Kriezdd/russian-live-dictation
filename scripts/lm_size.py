"""Paired development decodes with frozen VoxForge and two 50/50 train mixtures."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

from asr.engines import recognize_with_engine
from asr.lm import NGramLM
from asr.model import ASRModel
from scripts.compare_acoustics import validate
from scripts.compare_lm_dev import Interpolation
from scripts.generalization import LM, MODEL, ROOT, read
from scripts.order_mix import inputs
from scripts.order_report import metrics

TRAIN = {name: ROOT/name/"train.json" for name in ("20h", "93h")}
OUT = ROOT.parent/"local-audit/lm-size"


def check_splits(small, large, held, refs):
    if not small or not large:
        raise ValueError("Empty training data")
    if not {(r["sha256"], r["text"], r["speaker"]) for r in small} <= {
            (r["sha256"], r["text"], r["speaker"]) for r in large}:
        raise ValueError("Training sets are not nested")
    for key in ("speaker", "sha256", "source"):
        if {r[key] for r in large} & {r[key] for r in held}:
            raise ValueError("Development overlap: "+key)
    if set(refs) & {r["text"] for r in large}:
        raise ValueError("Development transcript in training")


def coverage(train, refs):
    """Count matching word sequences, excluding sentence boundaries."""
    from collections import Counter
    def grams(sentence, n):
        tokens = sentence.split()
        return zip(*(tokens[i:] for i in range(n)))
    result = {}
    for n in (1, 2, 3):
        counts = Counter(g for ref in refs for g in grams(ref, n))
        seen = {g for row in train for g in grams(row["text"], n) if g in counts}
        result[n] = [sum(counts[g] for g in seen), sum(counts.values())]
    return result


def decode(name, tags):
    model = ASRModel.load(MODEL, LM)
    if name in TRAIN:
        train = read(TRAIN[name])
        model.lm = Interpolation(model.lm, NGramLM.train(r["text"].split() for r in train))
        print(name, len(train), "sentences", len(model.lm.words), "LM types incl EOS", flush=True)
    engine = model.recognizer()
    decoded = {}
    for tag in tags:
        rows = []
        for reader, ref, signal in inputs(tag):
            result = recognize_with_engine(engine, signal, chunk_ms=100)
            rows.append((reader, ref, hashlib.sha256(signal.tobytes()).hexdigest(),
                         result.text, result.proc_sec))
        decoded[tag] = rows
        print(name, tag, len(rows), flush=True)
    return decoded


def pair(samples, decoded):
    rows = []
    if any(len(out) != len(samples) for out in decoded.values()):
        raise ValueError("Different sample counts")
    for i, (reader, ref, signal) in enumerate(samples):
        digest = hashlib.sha256(signal.tobytes()).hexdigest()
        row = dict(reader=reader, ref=ref, seconds=len(signal)/16000)
        for name, out in decoded.items():
            if out[i][:3] != (reader, ref, digest):
                raise ValueError("Mismatched sample")
            row[name], row[name+"_sec"] = out[i][3:]
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="+", choices=["C", "D", "E"])
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    samples = {tag: list(inputs(tag)) for tag in args.tags}
    for tag, batch in samples.items():
        validate(tag, batch)
    check_splits(read(TRAIN["20h"]), read(TRAIN["93h"]), read(ROOT/"validation.json"),
                 {ref for batch in samples.values() for _, ref, _ in batch})
    names = ["base", *TRAIN]
    with ProcessPoolExecutor(args.jobs) as pool:
        outputs = dict(zip(names, pool.map(decode, names, [list(samples)]*len(names))))
    from asr.g2p import Lexicon
    vocab = Lexicon.load(MODEL/"lexicon.txt")
    OUT.mkdir(exist_ok=True, parents=True)
    files = [*TRAIN.values(), Path(LM), MODEL/"config.json", MODEL/"acoustic.npz", MODEL/"lexicon.txt"]
    hashes = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    for tag, batch in samples.items():
        rows = pair(batch, {key: value[tag] for key, value in outputs.items()})
        report = metrics(rows, vocab, names)
        alt = [dict(row, base=row["20h"], base_sec=row["20h_sec"]) for row in rows]
        report["93h_vs_20h"] = metrics(alt, vocab, ("base", "93h"))["93h"]
        report["coverage"] = {key: coverage(read(path), [row["ref"] for row in rows])
                              for key, path in TRAIN.items()}
        print(tag, report, flush=True)
        report["sha256"] = hashes
        (OUT/(tag+".json")).write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
