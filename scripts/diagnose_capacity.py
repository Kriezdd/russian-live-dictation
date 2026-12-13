"""Compare all pronunciations of the reference and actual hypothesis on validation."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
from itertools import product
import numpy as np

from asr.audio import load_audio
from asr.features import FeatureExtractor
from asr.g2p import g2p_word
from asr.metrics import cer, wer, edit_ops
from asr.model import ASRModel
from scripts.analyze_ruls_lexicons import ROOT, read
from scripts.diagnose_ruls_phrases import forced

MODEL = "models/ru-gmm-20h-64-continued"
LM = "models/voxforge-ru/voxforge_ru.lm.bin"
OUT = ROOT / "refinement/diagnostics-64"
SOURCE = ROOT / "refinement/64-continued.tsv"


def best(text, frames, model):
    choices = [model.lexicon.prons.get(w) or [g2p_word(w)] for w in text.split()]
    scores = []
    for indices in product(*(range(len(c)) for c in choices)):
        seq = [c[i] for c, i in zip(choices, indices)]
        scores.append((forced(text, frames, model, seq), indices))
    (raw, acoustic, lm, total), indices = max(scores, key=lambda x: x[0][1])
    return dict(raw=raw, acoustic=acoustic, lm=lm, total=total,
                penalty=model.decoder_cfg.word_penalty*len(choices),
                combinations=len(scores), gain=round(acoustic-scores[0][0][1], 2),
                variants={i: j for i, j in enumerate(indices) if j})


def summary(rows):
    refs = [r["ref"] for r in rows]
    hyps = [r["hyp"] for r in rows]
    return dict(clips=len(rows), words=sum(len(x.split()) for x in refs),
                oov=sum(len(r["missing"]) for r in rows),
                errors=sum(sum(edit_ops(r.split(), h.split())) for r,h in zip(refs,hyps)),
                cer=cer(refs, hyps), wer=wer(refs, hyps),
                exact=sum(r == h for r,h in zip(refs,hyps)),
                ref_wins={k: sum(r["delta"][k] > 0 for r in rows) for k in rows[0]["delta"]},
                variants={side: sum(r[side]["gain"] > 0 for r in rows)
                          for side in ("reference","decoded")})


def main():
    model = ASRModel.load(MODEL, lm_bin=LM)
    rows = []
    for path, ref, hyp in read(SOURCE):
        missing = [w for w in ref.split() if w not in model.lexicon]
        assert all(w in model.lexicon for w in hyp.split())
        wav = load_audio(str(ROOT / path), 16000)
        fe = FeatureExtractor(model.feat_cfg, model.acoustic.cmn_prior)
        blocks = [fe.accept(wav[i:i+1600]) for i in range(0,len(wav),1600)]
        blocks.append(fe.flush())
        frames = np.concatenate([model.scorer.log_likelihoods(x) for x in blocks if len(x)])
        a, b = [best(t, frames, model) for t in (ref, hyp)]
        delta = {k: round(a[k]-b[k], 2) for k in ("raw","acoustic","lm","penalty","total")}
        delta["primary_total"] = round(delta["total"]-a["gain"]+b["gain"], 2)
        rows.append(dict(path=path, ref=ref, hyp=hyp, missing=missing,
                         reference=a, decoded=b, delta=delta))
    report = {name: summary([r for r in rows if bool(r["missing"]) == flag])
              for name, flag in (("known",False), ("with_oov",True))}
    assert len(rows) == 500 and sum(v["errors"] for v in report.values()) == 5416
    OUT.mkdir(exist_ok=True)
    print(report)
    for name, data in (("scores",rows),("summary",report)):
        (OUT / f"{name}.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,
                                                    allow_nan=False),encoding="utf8")


if __name__ == "__main__":
    main()
