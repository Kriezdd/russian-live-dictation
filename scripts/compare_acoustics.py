"""Decode both acoustic models on identical development audio with fixed VoxForge."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from asr.engines import recognize_with_engine
from asr.metrics import edit_ops
from asr.model import ASRModel
from scripts.generalization import LM, MODEL, ROOT


def cv_model(*, allow_missing=False):
    root = ROOT.parent/"local-audit"
    manifest = json.loads((root/"cv21/train-72000.json").read_text(encoding="utf8"))
    expected = {r["sha256"] for r in manifest}
    matches = []
    for checkpoint in root.glob("balanced-*/stage-64-5.npz"):
        path = checkpoint.parent
        rows = json.loads((path/"train.json").read_text(encoding="utf8"))
        if len(rows) == len(expected) and {r["sha256"] for r in rows} == expected:
            exported = path/"acoustic.npz"
            if exported.is_file() and exported.read_bytes() == checkpoint.read_bytes():
                matches.append(path)
    if not matches and allow_missing:
        return None
    if len(matches) != 1:
        raise ValueError(f"Expected one completed CV21 model, found {len(matches)}")
    return matches[0]


def validate(tag, samples):
    counts = Counter(reader for reader, _, _ in samples)
    expected = {"C": (54, 486), "E": (14, 140), "CV": (48, 470), "D": (16, 44)}
    if (len(samples), sum(len(ref.split()) for _, ref, _ in samples)) != expected[tag]:
        raise ValueError(f"Unexpected sample or word count for {tag}")
    if tag == "CV" and sorted(counts.values()) != [4]*12:
        raise ValueError("Expected four recordings per CV dev reader")
    if len({hashlib.sha256(x.tobytes()).digest() for _, _, x in samples}) != len(samples):
        raise ValueError("Duplicate audio")


def check_train_overlap(samples, training):
    """Reject transcript or PCM matches before decoding held-out audio."""
    from asr.g2p import normalize_text
    texts = {tuple(normalize_text(row["text"])) for row in training}
    hashes = {row["sha256"] for row in training}
    for _, ref, signal in samples:
        if tuple(normalize_text(ref)) in texts:
            raise ValueError("Reference transcript in CV21 training set")
        pcm = np.clip(np.rint(signal*32768), -32768, 32767).astype("<i2")
        if hashlib.sha256(pcm.tobytes()).hexdigest() in hashes:
            raise ValueError("Audio in CV21 training set")


def by_reader(rows):
    # Resample whole readers, keeping the paired systems and word counts together.
    totals = {}
    for row in rows:
        ref = row["ref"].split()
        base, candidate = (sum(edit_ops(ref, row[k].split())) for k in ("base", "candidate"))
        pair = totals.setdefault(row["reader"], [0, 0])
        pair[0] += candidate - base
        pair[1] += len(ref)
    delta, words = np.array(list(totals.values())).T
    index = np.random.default_rng(20261214).integers(len(words), size=(10000, len(words)))
    boot = 100 * delta[index].sum(1) / words[index].sum(1)
    return dict(better=int((delta < 0).sum()), worse=int((delta > 0).sum()),
                tied=int((delta == 0).sum()),
                delta_ci=np.percentile(boot, [2.5, 97.5]).round(2).tolist())


def evaluate(candidate, tags, training=None):
    from scripts.order_mix import inputs
    from scripts.order_report import metrics

    for name in ("config.json", "lexicon.txt"):
        if (MODEL/name).read_bytes() != (candidate/name).read_bytes():
            raise ValueError(f"Mismatch in {name}")
    paths = {"base": MODEL, "candidate": candidate}
    hashes = {k: hashlib.sha256((p/"acoustic.npz").read_bytes()).hexdigest()
              for k, p in paths.items()}
    if hashes["base"] == hashes["candidate"]:
        raise ValueError("Identical acoustic models")
    systems = {k: ASRModel.load(p, LM) for k, p in paths.items()}
    engines = {k: m.recognizer() for k, m in systems.items()}
    folder = ROOT.parent/"local-audit"/"paired-acoustics"/hashes["candidate"]
    folder.mkdir(parents=True, exist_ok=True)
    for tag in tags:
        if tag == "CV":
            from scripts.cv_dev import DATA, inputs as cv_inputs
            samples = list(cv_inputs())
            baseline = json.loads((DATA/(MODEL.name+"-results.json")).read_text(encoding="utf8"))
            prior = [(r["reader"], r["ref"], r["digest"]) for r in baseline["rows"]]
            if prior != [(s, ref, hashlib.sha256(x.tobytes()).hexdigest()) for s, ref, x in samples]:
                raise ValueError("CV dev differs from the recorded control")
        else:
            samples = list(inputs(tag))
        validate(tag, samples)
        if training is not None:
            check_train_overlap(samples, training)
        rows = []
        for i, (reader, ref, signal) in enumerate(samples):
            row = dict(reader=reader, ref=ref, seconds=len(signal)/16000)
            for key in (reversed(engines) if i % 2 else engines):
                result = recognize_with_engine(engines[key], signal)
                row[key] = result.text
                row[key+"_sec"] = result.proc_sec
            rows.append(row)
        report = metrics(rows, systems["base"].lexicon, tuple(engines))
        report["acoustic_sha256"] = hashes
        report["lm_sha256"] = hashlib.sha256(Path(LM).read_bytes()).hexdigest()
        if tag == "CV":
            report["readers"] = by_reader(rows)
        payload = json.dumps(report, indent=2)
        (folder/f"{tag}.json").write_text(payload, encoding="utf8")
        print(tag, payload, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path)
    parser.add_argument("tags", nargs="+", choices=["C", "E", "CV", "D"])
    args = parser.parse_args()
    if args.candidate == Path("cv21"):
        from scripts.cv21 import DATA
        from scripts.run_cv21 import check_manifest
        manifest = DATA/"train-72000.json"
        check_manifest(manifest)
        evaluate(cv_model(), args.tags, json.loads(manifest.read_text(encoding="utf8")))
    else:
        evaluate(args.candidate, args.tags)
