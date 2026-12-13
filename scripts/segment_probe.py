"""Closed-set recognition with reference-derived boundaries, no language model."""
import time
from collections import Counter
from itertools import groupby

import numpy as np

from asr.acoustic import AcousticModel
from asr.align import build_graph, viterbi
from asr.audio import load_audio
from asr.features import FeatureExtractor
from asr.g2p import Lexicon, g2p_word
from scripts.generalization import MODEL, ROOT, read, select


def classify(x, templates, ts):
    # All candidates must consume the entire segment, exit their last
    # state, and visit each emitting state at least once.
    k = max(map(len, templates))*3
    idx = np.zeros((len(templates), k), int)
    end = []
    for i, seq in enumerate(templates):
        n = 3*len(seq)
        idx[i, :n] = (np.array(seq)[:, None]*3+np.arange(3)).ravel()
        end.append(n-1)
    stay = np.log(ts[idx])
    leave = np.log1p(-ts[idx])
    d = np.full(idx.shape, -np.inf)
    d[:, 0] = x[0, idx[:, 0]]
    for frame in x[1:]:
        step = d+leave
        d += stay
        np.maximum(d[:, 1:], step[:, :-1], out=d[:, 1:])
        d += frame[idx]
    return int(np.argmax((d+leave)[np.arange(len(end)), end]))


def main():
    start = time.perf_counter()
    am = AcousticModel.load(MODEL / "acoustic.npz")
    lex = Lexicon.load(MODEL / "lexicon.txt")
    fe = FeatureExtractor(am.feat_cfg, am.cmn_prior)
    scorer = am.scorer()
    ids = am.phone_to_id
    def pron(w):
        return tuple(ids[p] for p in g2p_word(w))
    counts = Counter(w for r in read(ROOT/"20h/train.json") for w in r["text"].split())
    words = {}
    for w, _ in counts.most_common():
        if w in lex and pron(w) not in words.values():
            words[w] = pron(w)
        if len(words) == 64:
            break
    phones = [(i,) for i in range(len(ids)) if i != am.sil_id]
    print("phones", len(phones), "words", len(words), "g2p mismatches",
          sum(tuple(g2p_word(w)) not in lex.prons[w] for w in counts if w in lex))
    np.testing.assert_allclose(am.weights.sum(1), 1)
    print("weight, variance, transition range", am.weights.min(), am.vars.min(),
          am.trans_self.min(), am.trans_self.max())
    assert (am.vars > 0).all() and (am.weights > 0).all()
    for group, items in groupby(sorted(select(18), key=lambda r:r[0]), key=lambda r:r[0]):
        result = Counter()
        durations = []
        features = []
        occ = np.zeros_like(am.weights)
        for _, _, path, text in items:
            x = fe.extract(load_audio(str(path)))
            features.append(x)
            scores = scorer.log_likelihoods(x)
            seqs = [pron(w) for w in text.split()]
            g = build_graph(seqs, am.sil_id, am.trans_self, .3)
            alignment, _ = viterbi(g, scores[:, g.pid])
            if alignment is None:
                result["failed"] += 1
                continue
            pid = g.pid[alignment]
            result["sil"] += int((pid//3 == am.sil_id).sum())
            result["frames"] += len(pid)
            # Posterior mass of each Gaussian on the assigned state.
            for state in np.unique(pid):
                var = am.vars[state]
                z = x[pid == state, None]-am.means[state]
                ll = np.log(am.weights[state])-.5*(np.log(2*np.pi*var)+z*z/var).sum(-1)
                occ[state] += np.exp(ll-np.logaddexp.reduce(ll, axis=1)[:, None]).sum(0)
            pos = 0
            for w, seq in zip(text.split(), seqs):
                nodes = g.mandatory[pos:pos+3*len(seq)]
                pos += len(nodes)
                bounds = np.searchsorted(alignment, [*nodes[::3], nodes[-1]+1])
                if w in words:
                    i = classify(scores[bounds[0]:bounds[-1]], list(words.values()), am.trans_self)
                    result["word_ok"] += int(list(words)[i] == w)
                    result["word"] += 1
                for ph, a, b in zip(seq, bounds, bounds[1:]):
                    durations.append(b-a)
                    i = classify(scores[a:b], phones, am.trans_self)
                    result["phone_ok"] += int(phones[i][0] == ph)
                    result["phone"] += 1
        x = np.concatenate(features)
        if group == "A":
            mean, sd = x.mean(0), x.std(0)
        print(group, result, "duration p10/50/90", np.percentile(durations, [10,50,90]),
              "max mean shift", np.max(np.abs((x.mean(0)-mean)/sd)),
              "unseen states, mass<1", (occ.sum(1)==0).sum(), (occ<1).sum(), occ.size,
              "elapsed", time.perf_counter()-start, flush=True)


if __name__ == "__main__":
    main()
