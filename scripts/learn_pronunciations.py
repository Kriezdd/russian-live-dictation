"""Mine optional phone substitutions from train-only forced alignments."""
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from scripts.refine_acoustic import BASE, DATA
import numpy as np

from asr.acoustic import AcousticModel
from asr.align import build_graph, viterbi
from asr.audio import load_audio
from asr.cli import read_manifest
from asr.features import FeatureExtractor
from asr.g2p import Lexicon, g2p_word, normalize_text

REPORT = DATA / "pronunciations.json"
REDUCED = {"o": "a", "e": "i"}
VOICED = {"б": "b", "в": "v", "г": "g", "д": "d", "з": "z", "ж": "zh"}


def candidates(word, phones):
    for i, ph in enumerate(phones):
        if ph in REDUCED and "ё" not in word and sum(p in "aoueiy" for p in phones) > 1:
            yield i, REDUCED[ph]
    if word[-1] in VOICED:
        yield len(phones) - 1, VOICED[word[-1]]


def align(entries):
    model = AcousticModel.load(BASE / "acoustic.npz")
    ids = model.phone_to_id
    scorer = model.scorer()
    fe = FeatureExtractor(model.feat_cfg, model.cmn_prior)
    votes = defaultdict(list)
    for audio, text in entries:
        words = normalize_text(text)
        prons = [g2p_word(w) for w in words]
        graph = build_graph([[ids[p] for p in seq] for seq in prons],
                            model.sil_id, model.trans_self, 0.3)
        ll = scorer.log_likelihoods(fe.extract(load_audio(audio, 16000)))
        path, _ = viterbi(graph, ll[:, graph.pid])
        if path is None:
            raise ValueError(f"Alignment failed: {audio}")
        offsets = np.searchsorted(path, np.arange(0, len(graph.pid)+1, 3))
        pos = 1
        for word, seq in zip(words, prons):
            for i, alt in candidates(word, seq):
                lo, hi = offsets[pos+i:pos+i+2]
                t = np.arange(lo, hi)
                state = path[lo:hi] % 3
                gain = ll[t, ids[alt]*3+state] - ll[t, ids[seq[i]]*3+state]
                votes[word, i, alt].append(float(gain.sum()))
            pos += len(seq) + 1
    return votes


def main():
    entries = read_manifest(str(DATA / "train.tsv"))
    lex = Lexicon.load(BASE / "lexicon.txt")
    votes = defaultdict(list)
    with ProcessPoolExecutor(3) as pool:
        for block in pool.map(align, [entries[i::24] for i in range(24)]):
            for key, gains in block.items():
                votes[key].extend(gains)
    report = []
    for (word, i, alt), gains in sorted(votes.items()):
        if word not in lex or len(gains) < 5:
            continue
        wins = sum(g > 0 for g in gains)
        if wins / len(gains) < 0.6 or np.mean(gains) <= 0:
            continue
        seq = list(lex.prons[word][0])
        assert seq == g2p_word(word)
        seq[i] = alt
        report.append(dict(word=word, phones=seq, wins=wins, count=len(gains),
                           mean_gain=round(float(np.mean(gains)), 3)))
    print(len(report), "variants from", len(entries), "recordings")
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
