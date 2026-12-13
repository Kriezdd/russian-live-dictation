"""Separate score changes from search changes on saved RuLS alignments."""
import numpy as np
from asr.lm import BOS, EOS
from asr.metrics import edit_ops
from scripts.order_mix import ROOT, engines, read


def sentence(lm, text):
    hist = [BOS, BOS]
    score = 0.
    for word in text.split()+[EOS]:
        score += lm.logprob(word, hist)
        hist = [hist[-1], word]
    return score


def main():
    data = read(ROOT/"20h/triphones/rankings.json")
    systems = engines()
    assert len(data) == 500
    for name, engine in systems.items():
        lm = engine.decoder.lm
        wins = []
        errors = []
        choice = []
        for row in data:
            scores = row["scores"]
            values = [6*sentence(lm,t) for t in row["texts"]]
            if name == "base":
                np.testing.assert_allclose(values,[s["lm"] for s in scores], atol=.001, rtol=0.)
            total = [s["acoustic"][0]+s["penalty"]+v for s,v in zip(scores,values,strict=True)]
            ref, a, b = row["texts"]
            if not row["missing"] and a != ref:
                wins.append([values[0]>values[1], total[0]>total[1]])
            # Reference is never among candidates unless produced by a recognizer.
            index = int(total[2]>total[1])
            choice.append(index)
            errors.append([sum(edit_ops(ref.split(),t.split())) for t in (a,b)])
        n = sum(len(r["texts"][0].split()) for r in data)
        selected = np.array(errors)[np.arange(len(data)),choice]
        print(name, "pairs, LM/total wins", len(wins), np.sum(wins,axis=0),
              "errors base/other, oracle, picked, words", np.sum(errors,axis=0),
              np.min(errors,axis=1).sum(), selected.sum(), n, "WER", selected.sum()/n)


if __name__ == "__main__":
    main()
