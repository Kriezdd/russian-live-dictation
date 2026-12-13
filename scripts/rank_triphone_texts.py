"""Rank the reference and both stored decoder outputs by forced Viterbi scores."""
from scripts.cross_triphone_paths import context_emissions
from scripts.triphone_inventory import MODEL, OUT, contexts, phones
from scripts.diagnose_capacity import LM
from scripts.analyze_ruls_lexicons import ROOT, read
from asr.align import build_graph, viterbi
from asr.audio import load_audio
from asr.features import FeatureExtractor
from asr.lm import BOS, EOS
from asr.model import ASRModel
from itertools import product
import json
import numpy as np


def score(text, x, mono, model):
    words = text.split()
    variants = [model.lexicon.prons.get(w) or [phones(w)] for w in words]
    parent = model.acoustic
    ids = parent.phone_to_id
    cfg = model.decoder_cfg
    best = np.full(2, -np.inf)
    for pronunciation in product(*variants):
        graph = build_graph([[ids[p] for p in seq] for seq in pronunciation],
                            parent.sil_id, parent.trans_self, cfg.sil_prob)
        graph.init_lp[[0, 3]] = np.log([cfg.sil_prob, 1 - cfg.sil_prob])
        graph.final[-3:] = True
        target = graph.pid.copy()
        first = [model.context.first_state(*k) for seq in pronunciation for k in contexts(seq)]
        target[graph.mandatory] = (np.asarray(first)[:, None] + np.arange(3)).ravel()
        for i, emissions in enumerate((mono[:, graph.pid], context_emissions(x, target, model.context))):
            matrix = emissions.astype(float)
            matrix[-1, -4] += np.log1p(-np.clip(parent.trans_self[graph.pid[-4]], 1e-4, 1-1e-4))
            path, value = viterbi(graph, matrix)
            if path is not None:
                best[i] = max(best[i], value)
    if not np.isfinite(best).all():
        raise ValueError(text)
    history = [BOS, BOS]
    lm = 0
    for w in words + [EOS]:
        lm += model.lm.logprob(w, history)
        history = [history[-1], w]
    lm *= cfg.lm_scale
    penalty = cfg.word_penalty * len(words)
    return dict(acoustic=best.tolist(), lm=lm, penalty=penalty, total=(best+lm+penalty).tolist())


def summarize(rows):
    report = {}
    for i, name in enumerate(("mono", "triphone")):
        for metric in ("acoustic", "total"):
            counts = dict(ref_first=0, ref_second=0, ref_third=0, mono_hyp_wins=0,
                          tri_hyp_wins=0, hypotheses_tied=0)
            for row in rows:
                ref, mono, tri = [s[metric][i] for s in row["scores"]]
                rank = sum(v > ref for v in {row["texts"][1]: mono, row["texts"][2]: tri}.values())
                counts[("ref_first", "ref_second", "ref_third")[rank]] += 1
                counts["mono_hyp_wins" if mono > tri else "tri_hyp_wins" if tri > mono
                       else "hypotheses_tied"] += 1
            report[f"{name}_{metric}"] = counts
    return report


def main():
    model = ASRModel.load(MODEL, LM, OUT / "mean-offsets.npz")
    scorer = model.acoustic.scorer()
    extractor = FeatureExtractor(model.feat_cfg, model.acoustic.cmn_prior)
    baseline, experiment = [read(OUT / f"validation-{name}.tsv") for name in ("fallback", "triphone")]
    manifest = read(ROOT / "validation.tsv")
    rows = []
    for a, b, item in zip(baseline, experiment, manifest, strict=True):
        assert a[:2] == b[:2] == item
        audio, ref = item
        texts = [ref, a[2], b[2]]
        assert all(w in model.lexicon for hyp in texts[1:] for w in hyp.split())
        x = extractor.extract(load_audio(str(ROOT / audio), 16000))
        mono = scorer.log_likelihoods(x)
        scores = {t: score(t, x, mono, model) for t in dict.fromkeys(texts)}
        rows.append(dict(audio=audio, texts=texts, missing=[w for w in ref.split() if w not in model.lexicon],
                         scores=[scores[t] for t in texts]))
    assert len(rows) == 500
    report = {name: summarize(group) for name, group in (
        ("all", rows), ("known", [r for r in rows if not r["missing"]]),
        ("with_oov", [r for r in rows if r["missing"]]))}
    for name, data in (("rankings", rows), ("ranking-summary", report)):
        (OUT / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                                     allow_nan=False), encoding="utf8")
    print(json.dumps(report["all"]))


if __name__ == "__main__":
    main()
