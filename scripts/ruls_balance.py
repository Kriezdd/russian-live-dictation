"""Equal-duration RuLS single-reader controls versus a balanced five-reader subset."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import shutil

from asr.acoustic import AcousticModel
from asr.config import TrainConfig
from asr.g2p import all_phones, g2p_word
from asr.train import train_acoustic
from scripts.diversity_pilot import choose
from scripts.generalization import ROOT, MODEL, read

OUT = ROOT.parent/"local-audit/ruls-balance-v1"


def prepare():
    source = ROOT/"20h/train.json"
    train = read(source)
    held = read(ROOT/"validation.json")+read(ROOT/"test.json")
    speakers = sorted({r["speaker"] for r in train})
    if len(speakers) != 5:
        raise ValueError("Expected five RuLS train readers")
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, speaker in enumerate([*speakers, None]):
        name = f"single-{i}" if speaker is not None else "balanced"
        pool = [dict(r, path=str((source.parent/r["path"]).resolve()))
                for r in train if speaker is None or r["speaker"] == speaker]
        manifest = OUT/(name+".json")
        manifest.write_text(json.dumps(pool), encoding="utf8")
        n = 1 if speaker is not None else 5
        rows, used = choose(manifest, 900, n, 900/n+12, held)
        payload = json.dumps(rows, sort_keys=True).encode()
        folder = OUT/(name+"-"+hashlib.sha256(payload).hexdigest()[:16])
        folder.mkdir(exist_ok=True)
        (folder/"selected.json").write_bytes(payload)
        print(name, len(rows), round(sum(used.values()), 3),
              sorted(round(v, 3) for v in used.values()), flush=True)
        jobs.append(folder)
    return jobs


def train(folder):
    rows = read(folder/"selected.json")
    items = [(r["path"], [g2p_word(w) for w in r["text"].split()]) for r in rows]
    cfg = AcousticModel.load(MODEL/"acoustic.npz").feat_cfg
    model = None
    with (folder/"run.log").open("a", encoding="utf8") as log:
        for mix, count in ((1, 4), (2, 3), (4, 3)):
            checkpoint = folder/f"stage-{mix}.npz"
            if not checkpoint.exists():
                tmp = folder/"training.npz"
                model = train_acoustic(items, all_phones(), cfg,
                    TrainConfig(mixtures=[mix], iters=[count], n_jobs=1),
                    str(folder/"cache"), str(tmp), reuse_feats=True, initial=model,
                    log=lambda s: print(s, file=log, flush=True))
                tmp.replace(checkpoint)
            else:
                model = AcousticModel.load(checkpoint)
    shutil.copyfile(checkpoint, folder/"acoustic.npz")
    for name in ("config.json", "lexicon.txt"):
        shutil.copyfile(MODEL/name, folder/name)
    print("ready", folder.name, flush=True)


def evaluate(folder):
    from asr.engines import recognize_with_engine
    from asr.metrics import edit_ops
    from asr.model import ASRModel
    from scripts.compare_acoustics import validate
    from scripts.generalization import LM
    from scripts.order_mix import inputs
    from scripts.order_report import metrics

    engine = ASRModel.load(folder, LM).recognizer()
    reports = {}
    for tag in ("D", "C"):
        samples = list(inputs(tag))
        validate(tag, samples)
        rows, errors = [], []
        digest = hashlib.sha256()
        for reader, ref, signal in samples:
            digest.update(hashlib.sha256(signal.tobytes()).digest())
            digest.update(hashlib.sha256(ref.encode()).digest())
            result = recognize_with_engine(engine, signal)
            rows.append(dict(reader=reader, ref=ref, seconds=len(signal)/16000,
                             base=result.text, base_sec=result.proc_sec))
            errors.append(sum(edit_ops(ref.split(), result.text.split())))
        report = metrics(rows, engine.model.lexicon, ("base",))
        report.update(errors=errors, sample_hash=digest.hexdigest(),
                      lengths=[len(row["ref"].split()) for row in rows])
        reports[tag] = report
        (folder/(tag+".json")).write_text(json.dumps(report), encoding="utf8")
        print(folder.name, tag, report["base"], flush=True)
    return reports


def summarize(results):
    import numpy as np
    if len(results) != 6:
        raise ValueError("Expected five controls and one balanced model")
    for tag in ("D", "C"):
        rows = [r[tag] for r in results]
        if len({r["sample_hash"] for r in rows}) != 1:
            raise ValueError("Different recordings or references")
        words = np.array(rows[0]["lengths"])
        errors = np.array([r["errors"] for r in rows])
        delta = errors[-1] - errors[:-1].mean(axis=0)
        idx = np.random.default_rng(20261214).integers(len(words), size=(10000, len(words)))
        boot = 100*delta[idx].sum(axis=1)/words[idx].sum(axis=1)
        print(tag, "mean single WER", round(100*errors[:-1].sum()/5/words.sum(), 2),
              "balanced minus mean (pp)", round(100*delta.sum()/words.sum(), 2),
              "phrase bootstrap", np.percentile(boot, [2.5, 97.5]).round(2))


def phones(folder):
    from scripts.phone_confusions import analyze
    from contextlib import redirect_stdout
    from io import StringIO
    model = AcousticModel.load(folder/"acoustic.npz")
    log = StringIO()
    with redirect_stdout(log):
        for tag in ("D", "C"):
            analyze(tag, model)
    return folder.name, log.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--phones-only", action="store_true")
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    folders = prepare()
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(train, folders))
    if args.phones_only:
        with ProcessPoolExecutor(args.jobs) as pool:
            for name, log in pool.map(phones, folders):
                print(name, log, sep="\n", flush=True)
    elif not args.train_only:
        with ProcessPoolExecutor(args.jobs) as pool:
            summarize(list(pool.map(evaluate, folders)))


if __name__ == "__main__":
    main()
