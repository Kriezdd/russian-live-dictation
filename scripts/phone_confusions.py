"""Phone confusions on reference-derived boundaries. No language model."""
import argparse
from collections import Counter
import time

import numpy as np

from asr.acoustic import AcousticModel
from asr.align import build_graph, viterbi
from asr.features import FeatureExtractor
from asr.g2p import VOWELS, g2p_word
from scripts.order_mix import MODEL, inputs
from scripts.segment_probe import classify


def analyze(tag, model):
    fe = FeatureExtractor(model.feat_cfg, model.cmn_prior)
    scorer = model.scorer()
    ids = model.phone_to_id
    phones = [(i,) for i in range(len(ids)) if i != model.sil_id]
    conf = Counter()
    frames = silence = failed = clips = 0
    durations = []
    for _, ref, wave in inputs(tag):
        clips += 1
        seq = [[ids[p] for p in g2p_word(w)] for w in ref.split()]
        graph = build_graph(seq, model.sil_id, model.trans_self, .3)
        scores = scorer.log_likelihoods(fe.extract(wave))
        path, _ = viterbi(graph, scores[:,graph.pid])
        if path is None:
            failed += 1
            continue
        frames += len(path)
        silence += int((graph.pid[path]//3 == model.sil_id).sum())
        for node in graph.mandatory[::3]:
            a, b = np.searchsorted(path, [node, node+3])
            pred = classify(scores[a:b], phones, model.trans_self)
            ref_phone = model.phones[graph.pid[node]//3]
            hyp_phone = model.phones[phones[pred][0]]
            conf[ref_phone, hyp_phone] += 1
            durations.append(b-a)
    errors = Counter({pair:n for pair,n in conf.items() if pair[0] != pair[1]})
    print(tag, "clips failed frames silence", clips,failed,frames,silence,
          "median duration", np.median(durations))
    for name, group in (("all",set(ids)),("vowels", set(VOWELS)),("consonants",set(ids)-set(VOWELS))):
        n = sum(v for (a,b),v in conf.items() if a in group)
        ok = sum(v for (a,b),v in conf.items() if a in group and a == b)
        print(name, ok,n, round(ok/max(n,1),4))
    print("top errors",errors.most_common(8))
    for a,b in (("a","o"),("o","a"),("e","i"),("i","e")):
        print(a,b,conf[a,b],sum(v for (p,_),v in conf.items() if p == a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags",nargs="+",choices=list("BCDE"))
    am = AcousticModel.load(MODEL/"acoustic.npz")
    for tag in parser.parse_args().tags:
        start = time.perf_counter()
        analyze(tag, am)
        print("elapsed",time.perf_counter()-start)
