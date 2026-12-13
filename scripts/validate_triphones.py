"""Matched streaming validation on the 500 saved 64-continued references."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import json

import numpy as np

from asr.audio import load_audio
from asr.decoder import LexiconTree
from asr.engines import recognize_with_engine
from asr.model import ASRModel
from scripts.evaluate_refinement import RESULTS, ROOT, read, summarize
from scripts.triphone_inventory import MODEL, OUT


def evaluate(mode):
    offsets = "responsibility-offsets.npz" if mode == "responsibility" else "mean-offsets.npz"
    model = ASRModel.load(MODEL, lm_bin="models/voxforge-ru/voxforge_ru.lm.bin",
                          context_offsets=OUT / offsets)
    if mode == "fallback":
        model.context.groups.clear()
        parent = model.acoustic
        original = LexiconTree(model.lexicon, parent.phone_to_id, parent.sil_id, parent.trans_self)
        for name, value in vars(original).items():
            np.testing.assert_equal(getattr(model.tree, name), value)
        model.set_scorer(parent.scorer())
    engine = model.recognizer()
    engine.model.scorer  # exclude lazy scorer construction from both measurements
    baseline = read(RESULTS / "64-continued.tsv")
    if [r[:2] for r in baseline] != read(ROOT / "validation.tsv"):
        raise ValueError("Validation references differ")
    path = OUT / f"validation-{mode}.tsv"
    elapsed = seconds = 0
    with path.open("w", encoding="utf8", buffering=1) as f:
        for audio, ref, old in baseline:
            result = recognize_with_engine(engine, load_audio(str(ROOT / audio), 16000))
            print(audio, ref, result.text, sep="\t", file=f)
            elapsed += result.proc_sec
            seconds += result.audio_sec
    rows = read(path)
    report = summarize(rows, baseline)
    report.update(rtf=elapsed / seconds, audio_sec=seconds,
                  identical=sum(r == b for r, b in zip(rows, baseline)))
    path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf8")
    if mode == "fallback" and report["identical"] != len(rows):
        raise ValueError("Fallback hypotheses differ")
    print(mode, report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fallback", "triphone", "responsibility"))
    mode = parser.parse_args().mode
    for run in ([mode] if mode else ["fallback", "triphone"]):
        evaluate(run)
