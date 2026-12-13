"""Compare emission log likelihoods on fixed reference paths on real validation."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import numpy as np

from asr.acoustic import logsumexp
from asr.context_acoustic import ContextAcoustics
from scripts.triphone_inventory import (DATA, MODEL, OUT, FeatureExtractor, build_graph,
                                        contexts, load_audio, normalize_text, phones, viterbi)


def aligned_scores(x, states, model):
    """Score only the occupied state, bounding intermediate array sizes."""
    scores = []
    for i in range(0, len(x), 64):
        ids = states[i:i + 64]
        var = model.vars[ids]
        diff = x[i:i + 64, None, :] - model.means[ids]
        ll = np.log(np.maximum(model.weights[ids], 1e-10)) - 0.5 * (
            np.log(2 * np.pi * var) + diff**2 / var).sum(axis=-1)
        scores.extend(logsumexp(ll))
    return np.asarray(scores)


def main():
    context = ContextAcoustics(MODEL / "acoustic.npz", OUT / "mean-offsets.npz")
    model = context.parent
    extractor = FeatureExtractor(model.feat_cfg, model.cmn_prior)
    scorer = model.scorer()
    ids = model.phone_to_id
    labels = ["pause", "mono", "left", "exact"]
    counts = np.zeros(4, dtype=int)
    changes = np.zeros(4)
    mono_sum = tri_sum = positive = 0
    entries = (DATA.parent / "validation.tsv").read_text(encoding="utf8").splitlines()
    for line in entries:
        audio, ref = line.split("\t")
        words = [phones(w) for w in normalize_text(ref)]
        graph = build_graph([[ids[p] for p in w] for w in words], model.sil_id, model.trans_self, 0.3)
        x = extractor.extract(load_audio(str(DATA.parent / audio), 16000))
        emissions = scorer.log_likelihoods(x)
        path, _ = viterbi(graph, emissions[:, graph.pid])
        if path is None:
            raise ValueError(audio)
        states = graph.pid[path]
        keys = [k for w in words for k in contexts(w)]
        first = np.array([context.first_state(*k) for k in keys])
        groups = np.array([3 if k in context.groups else 2 if s >= model.n_pstates else 1
                           for k, s in zip(keys, first)])
        group = np.zeros(len(graph.pid), dtype=int)
        group[graph.mandatory] = groups.repeat(3)
        group = group[path]
        target = graph.pid.copy()
        target[graph.mandatory] = (first[:, None] + np.arange(3)).ravel()
        adapted = target[path] - model.n_pstates
        shifted = x.astype(float)
        keep = adapted >= 0
        np.testing.assert_array_equal(context.states[adapted[keep]], states[keep])
        shifted[keep] -= context.offsets[adapted[keep]]
        mono = aligned_scores(x, states, model)
        tri = aligned_scores(shifted, states, model)
        np.testing.assert_allclose(mono, emissions[np.arange(len(x)), states], atol=0.001)
        np.testing.assert_array_equal(mono[~keep], tri[~keep])
        delta = tri - mono
        counts += np.bincount(group, minlength=4)
        changes += np.bincount(group, weights=delta, minlength=4)
        positive += int(delta.sum() > 0)
        mono_sum += mono.sum()
        tri_sum += tri.sum()
    report = dict(clips=len(entries), improved_clips=positive, frames=int(counts.sum()),
                  mono_per_frame=mono_sum/counts.sum(), triphone_per_frame=tri_sum/counts.sum(),
                  groups={k: dict(frames=int(n), delta_per_frame=d/n) for k,n,d in zip(labels,counts,changes)})
    result = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "fixed-path-validation.json").write_text(result + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
