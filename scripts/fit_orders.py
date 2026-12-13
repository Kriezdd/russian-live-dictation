"""Fit only on the 20h training transcripts, without dev or test references."""
import hashlib
import json
from pathlib import Path

import numpy as np

from asr.lm import BOS, EOS, PocketSphinxLM, order_probabilities
from scripts.order_mix import TRAIN, LM, OUT, read


def fit(p):
    if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.all(np.isfinite(p) & (p > 0)):
        raise ValueError("Three positive likelihoods required per event")
    w = np.full(3, 1/3)
    for _ in range(500):
        post = p*w
        new = (post/post.sum(1, keepdims=True)).mean(0)
        if np.max(abs(w-new)) < 1e-8:
            return new
        w = new
    raise RuntimeError("EM did not converge")


def main():
    lm = PocketSphinxLM(LM)
    events = []
    for row in read(TRAIN):
        history = [BOS, BOS]
        for word in row["text"].split()+[EOS]:
            events.append(order_probabilities(lm, word, history))
            history = [history[-1], word]
    w = fit(np.array(events))
    # Match the original Windows training manifest, including CRLF.
    manifest = TRAIN.read_text(encoding="utf8").replace("\n","\r\n").encode()
    config = dict(weights=w.tolist(), events=len(events),
                  hashes=[hashlib.sha256(data).hexdigest() for data in (manifest, Path(LM).read_bytes())])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"config.json").write_text(json.dumps(config), encoding="utf8")
    print(config)


if __name__ == "__main__":
    main()
