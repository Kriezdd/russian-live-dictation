"""Count within-word triphones and aligned HMM state occupancy on RuLS train."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from asr.acoustic import AcousticModel
from asr.align import build_graph, viterbi
from asr.audio import load_audio
from asr.features import FeatureExtractor
from asr.g2p import Lexicon, g2p_word, normalize_text

DATA = Path("data/ruls-pilot/20h")
OUT = DATA / "triphones"
MODEL = Path("models/ru-gmm-20h-64-continued")
phones = lru_cache(None)(g2p_word)


def contexts(seq):
    return zip(["#", *seq], seq, [*seq[1:], "#"])


def align(rows):
    model = AcousticModel.load(MODEL / "acoustic.npz")
    scorer = model.scorer()
    fe = FeatureExtractor(model.feat_cfg, model.cmn_prior)
    ids = model.phone_to_id
    counts = defaultdict(Counter)
    frames = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    total = 0
    for row in rows:
        words = [phones(w) for w in normalize_text(row["text"])]
        graph = build_graph([[ids[p] for p in seq] for seq in words],
                            model.sil_id, model.trans_self, 0.3)
        x = fe.extract(load_audio(str(DATA / row["path"]), 16000))
        path, _ = viterbi(graph, scorer.log_likelihoods(x)[:, graph.pid])
        if path is None:
            raise ValueError(row["path"])
        total += len(path)
        occupancy = np.bincount(path, minlength=len(graph.pid))[graph.mandatory].reshape(-1, 3)
        if occupancy.min() < 1:
            raise ValueError("Empty mandatory state")
        keys = (key for seq in words for key in contexts(seq))
        for key, n in zip(keys, occupancy, strict=True):
            counts[key][row["speaker"]] += 1
            frames[key] += n
    return dict(counts), dict(frames), total


def main():
    rows = json.loads((DATA/"train.json").read_text(encoding="utf8"))
    assert len(rows) == 11909 and len({r["speaker"] for r in rows}) == 5
    counts = defaultdict(Counter)
    frames = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    total = 0
    with ProcessPoolExecutor(5) as pool:
        for part, occ, n in pool.map(align, [rows[i::15] for i in range(15)]):
            total += n
            for key, speakers in part.items():
                counts[key].update(speakers)
                frames[key] += occ[key]
    freq = Counter({key: sum(c.values()) for key,c in counts.items()})
    report = dict(clips=len(rows), frames=total, speech_frames=sum(int(f.sum()) for f in frames.values()),
                  phones=sum(freq.values()), contexts=len(freq), singletons=sum(n==1 for n in freq.values()),
                  one_reader=sum(len(c)==1 for c in counts.values()), thresholds=[])
    for minimum in (100, 500, 1000, 3000):
        kept = [k for k in freq if len(counts[k]) >= 3 and min(frames[k]) >= minimum]
        report["thresholds"].append(dict(min_frames_per_state=minimum, contexts=len(kept),
                                          occurrences=sum(freq[k] for k in kept)))
    lex = Lexicon.load(MODEL / "lexicon.txt")
    vocab = {key for variants in lex.prons.values() for seq in variants for key in contexts(seq)}
    report.update(lexicon_contexts=len(vocab), unseen_contexts=len(vocab-freq.keys()))
    print(report)
    OUT.mkdir(exist_ok=True)
    (OUT/"summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    with (OUT/"inventory.tsv").open("w",encoding="utf8") as f:
        print("left","center","right","count","readers","s0","s1","s2",sep="\t",file=f)
        for key in sorted(freq):
            print(*key,freq[key],len(counts[key]),*frames[key],sep="\t",file=f)


if __name__ == "__main__":
    main()
