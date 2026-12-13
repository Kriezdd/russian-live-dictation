"""Aggregate paired dev errors, language scores and uncertainty. No transcripts in output."""
from collections import Counter
import math
from pathlib import Path

import numpy as np

from asr.lm import BOS, EOS, NGramLM, PocketSphinxLM
from scripts.generalization import ROOT, LM, read


def main():
    base = Path("data/local-audit")
    rows = [read(p) for p in sorted((base/"corrected").glob("[0-9]*.json"))]
    assert len(rows) == 178
    old = [read(p) for p in sorted((base/"original").glob("[0-9]*.json"))]
    assert all(r["file"] == s["file"] for r, s in zip(rows, old, strict=True))
    print("changes", sum(r["hyp"] != s["hyp"] for r, s in zip(rows, old)))
    lm = PocketSphinxLM(LM)
    def raw(word, history):
        context = [BOS] if history == [BOS, BOS] else history
        return lm.logmath.log_to_ln(lm.model.prob([word, *reversed(context)]))
    vocab = set()
    with Path(LM).with_suffix(".complete.arpa").open(encoding="utf8") as f:
        for row in f:
            if row.strip() == "\\1-grams:":
                break
        for row in f:
            if not row.strip():
                break
            vocab.add(row.split()[1])
    print("VoxForge vocab, unk", len(vocab), "<unk>" in vocab)
    # Compare only on complete common-vocabulary references. An unknown
    # word has no proper mass in closed VoxForge, so never use the floor as P(unk).
    sentences = [r["text"].split() for r in read(ROOT/"20h/train.json")]
    train = NGramLM.train(sentences)
    common = set(train.vocab()) & vocab
    rng = np.random.default_rng(20261213)
    for tag in "ABCD":
        group = [r for r in rows if r["group"] == tag]
        err = np.array([sum(r["errors"]) for r in group])
        words = np.array([r["n"] for r in group])
        indices = rng.integers(len(group), size=(10000,len(group)))
        boot = err[indices].sum(1)/words[indices].sum(1)
        known = [r for r in group if not r["oov"]]
        print(tag, "conditional CI", np.round(np.percentile(boot,[2.5,97.5]),4),
              "known errors/words", sum(sum(r["errors"]) for r in known),sum(r["n"] for r in known))
        stats = Counter()
        for r in group:
            tokens = r["ref"].split()
            stats["oov"] += sum(w not in vocab for w in tokens)
            if set(tokens) <= vocab:
                stats["n"] += len(tokens)+1
                history = [BOS, BOS]
                for w in tokens+[EOS]:
                    stats["log"] += raw(w, history)
                    history = [history[-1], w]
            if set(tokens) <= common:
                stats["common"] += len(tokens)+1
                h = [BOS, BOS]
                for w in tokens+[EOS]:
                    a, b = raw(w,h), train.logprob(w,h)
                    stats["vox"] += a
                    stats["ruls"] += b
                    stats["mix"] += np.logaddexp(a,b)-math.log(2)
                    h = [h[-1],w]
            if r["oov"] or r["ref"] == r["hyp"] or any(v[0] is None for v in r["scores"]):
                continue
            a, l = np.subtract(*r["scores"])
            diff = r["n"]-len(r["hyp"].split())
            stats["pairs"] += 1
            stats["without"] += int(a+6*l > 0)
            stats["with"] += int(a+6*l-10*diff > 0)
            stats["shorter"] += int(diff>0)
            stats["acoustic"] += a
            stats["frames"] += r["frames"]
        def ppl(k,n):
            return round(math.exp(-stats[k]/stats[n]),1) if stats[n] else None
        print("LM OOV, IV+EOS, PPL", stats["oov"],stats["n"],ppl("log","n"),
              "common+EOS, PPL Vox/train/half", stats["common"],
              [ppl(k,"common") for k in ("vox","ruls","mix")],
              "pairs, wins without/with penalty, shorter, delta/frame",
              *[stats[k] for k in ("pairs","without","with","shorter")],
              round(stats["acoustic"]/max(1,stats["frames"]),3))


if __name__ == "__main__":
    main()
