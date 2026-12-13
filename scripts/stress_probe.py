"""Diagnostic, never used for training or live G2P. Uppercase marks primary stress."""
from collections import Counter
import time

import numpy as np

from asr.acoustic import AcousticModel
from asr.align import build_graph, viterbi
from asr.audio import load_audio
from asr.features import FeatureExtractor
from asr.g2p import VOWELS, g2p_word
from scripts.generalization import MODEL, ROOT, read
from scripts.segment_probe import classify

# Hand annotation of frequent polysyllables from 20h train. Skip ambiguous forms.
MARKED = """
онА егО Это бЫло тОлько когдА негО онИ мОжет своЕй Очень тогО ничегО Этого чтОбы
Этом своЮ опЯть Этой потомУ потОм котОрые онО Этот рУсской бУдто человЕк никогдА
бОльше всегО какОй тогдА котОрый своегО своИх наконЕц одИн своИ бОлее другОй нАдо
лицО хотЯ гОлову мнОго мОжно пОсле почтИ моЕй человЕка говорИт дЕло томУ конЕчно
тОже спросИл давнО хорошО Именно нЕсколько совсЕм котОрая моЯ однОй такОй любОвь
чегО нУжно однО вообщЕ совершЕнно однА говорИл иногдА своИм мАло котОрой лИчности
дОлго котОрое тИхо когО говорИть однАко тОчно такОе почемУ онЕгин прОсто котОрую
могУ какОе говорИла прАво котОрого скОро казАлось никтО нарОда Образом гОлос стАло
хотЕл продолжАл котОрых
""".split()


def stress_index(marked):
    vowels = [c for c in marked if c.lower() in "аеёиоуыэюя"]
    if sum(c.isupper() for c in vowels) != 1:
        raise ValueError(marked)
    return next(i for i,c in enumerate(vowels) if c.isupper())


def main():
    start = time.perf_counter()
    stress = {w.lower():stress_index(w) for w in MARKED}
    train = {w for r in read(ROOT/"20h/train.json") for w in r["text"].split()}
    assert len(stress) == len(MARKED) and set(stress) <= train
    model = AcousticModel.load(MODEL/"acoustic.npz")
    fe = FeatureExtractor(model.feat_cfg, model.cmn_prior)
    scorer = model.scorer()
    ids = model.phone_to_id
    phones = [(i,) for i in range(len(ids)) if i != model.sil_id]
    stats = Counter()
    observed = set()
    shifts = {"stressed": [], "unstressed": []}
    for r in read(ROOT/"validation.json"):
        words = r["text"].split()
        if not set(words).intersection(stress):
            continue
        seqs = [g2p_word(w) for w in words]
        graph = build_graph([[ids[p] for p in seq] for seq in seqs], model.sil_id, model.trans_self, .3)
        scores = scorer.log_likelihoods(fe.extract(load_audio(str(ROOT/r["path"]))))
        path, baseline = viterbi(graph, scores[:,graph.pid])
        if path is None:
            stats["failed"] += 1
            continue
        stats["aligned"] += 1
        pos = 0
        for wi, (word, seq) in enumerate(zip(words, seqs, strict=True)):
            nodes = graph.mandatory[pos:pos+3*len(seq):3]
            pos += 3*len(seq)
            if word not in stress:
                continue
            observed.add(word)
            syllable = -1
            for pi, (p,node) in enumerate(zip(seq,nodes,strict=True)):
                if p in VOWELS:
                    syllable += 1
                if p != "o":
                    continue
                a,b = np.searchsorted(path,[node,node+3])
                k = classify(scores[a:b], phones, model.trans_self)
                pred = model.phones[phones[k][0]]
                kind = "stressed" if syllable == stress[word] else "unstressed"
                stats[kind] += 1
                # One substitution per comparison. Rebuild transitions as
                # well as emissions, with the reference words kept fixed.
                variant = [[ids[p] for p in seq] for seq in seqs]
                variant[wi][pi] = ids["a"]
                alt = build_graph(variant, model.sil_id, model.trans_self, .3)
                _, value = viterbi(alt, scores[:,alt.pid])
                shifts[kind].append(value-baseline)
                stats[kind+"_"+(pred if pred in ("o","a") else "other")] += 1
    for key, values in shifts.items():
        print(key, len(values), sum(v>0 for v in values), np.median(values), np.mean(values))
    print(len(stress),len(observed),stats,time.perf_counter()-start)


if __name__ == "__main__":
    main()
