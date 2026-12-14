"""Causal CMN prior from preceding utterances of the same reader, dev only."""
import argparse
import json
from time import perf_counter

import numpy as np

from asr.engines import recognize_with_engine
from asr.model import ASRModel
from scripts.compare_acoustics import validate
from scripts.generalization import LM, MIC, MODEL, ROOT, read


class SessionMeans:
    def __init__(self, prior, weight):
        self.prior = np.array(prior, dtype=np.float64, copy=True)
        self.weight = weight
        self.history = {}

    def current(self, reader):
        if reader not in self.history:
            return self.prior.copy()
        total, count = self.history[reader]
        return (total + self.weight*self.prior) / (count + self.weight)

    def observe(self, reader, frames):
        if not len(frames):
            return
        if frames.ndim != 2 or frames.shape[1:] != self.prior.shape or not np.isfinite(frames).all():
            raise ValueError("Invalid static features")
        total, count = self.history.get(reader, (np.zeros_like(self.prior), 0))
        self.history[reader] = (total + frames.sum(axis=0, dtype=np.float64), count + len(frames))


def decode(model, samples):
    base = model.recognizer()
    adapted = model.recognizer()
    means = SessionMeans(model.acoustic.cmn_prior, model.feat_cfg.cmn_prior_weight)
    rows = []
    for i, (reader, ref, signal) in enumerate(samples):
        initial = reader not in means.history
        row = dict(reader=reader, ref=ref, seconds=len(signal)/model.feat_cfg.sample_rate)
        adapted.fe.cmn_prior = means.current(reader)
        pair = [("base", base), ("adapted", adapted)]
        for key, engine in (reversed(pair) if i % 2 else pair):
            result = recognize_with_engine(engine, signal)
            row[key] = result.text
            row[key+"_sec"] = result.proc_sec
        if initial and row["base"] != row["adapted"]:
            raise ValueError("Cold-start mismatch")
        start = perf_counter()
        means.observe(reader, adapted.fe.static_frames(signal))
        row["adapted_sec"] += perf_counter() - start
        rows.append(row)
        if (i+1) % 10 == 0:
            print(i+1, flush=True)
    return rows


def sessions(tag, samples):
    if tag == "C":
        yield samples
        return
    offset = 0
    for recording in read(MIC/"results.json")["recordings"]:
        phrases = recording["phrases"]
        end = 0
        for p in phrases:
            if p["start"] < end or p["end"] <= p["start"]:
                raise ValueError("Overlapping or unordered microphone segments")
            end = p["end"]
        yield samples[offset:offset+len(phrases)]
        offset += len(phrases)
    if offset != len(samples):
        raise ValueError("Inconsistent microphone segmentation")


def evaluate(tag):
    from scripts.order_mix import inputs
    from scripts.order_report import metrics

    samples = list(inputs(tag))
    validate(tag, samples)
    model = ASRModel.load(MODEL, LM)
    rows = [row for session in sessions(tag, samples) for row in decode(model, session)]
    report = metrics(rows, model.lexicon, ("base", "adapted"))
    report["readers"] = len({r["reader"] for r in rows})
    folder = ROOT.parent/"local-audit"/"session-cmn"
    folder.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2)
    (folder/f"{tag}.json").write_text(payload, encoding="utf8")
    print(tag, payload, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="+", choices=["C", "D"])
    for tag in parser.parse_args().tags:
        evaluate(tag)
