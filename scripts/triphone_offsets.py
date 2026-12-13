"""Fit a shared mean offset to each tied state on monophone Viterbi boundaries."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json

import numpy as np

from scripts.triphone_inventory import (AcousticModel, DATA, FeatureExtractor, MODEL, OUT,
                                        build_graph, contexts, load_audio, normalize_text,
                                        phones, viterbi)
from scripts.triphone_tying import resolve


def aligned_batches(rows, model):
    mapping = json.loads((OUT / "tying-map.json").read_text(encoding="utf8"))
    exact, left = [set(map(tuple, mapping[k])) for k in ("exact", "left")]
    keys = sorted(exact | left)
    indices = {k: i for i, k in enumerate(keys)}
    extractor = FeatureExtractor(model.feat_cfg, model.cmn_prior)
    scorer = model.scorer()
    ids = model.phone_to_id
    for row in rows:
        words = [phones(w) for w in normalize_text(row["text"])]
        graph = build_graph([[ids[p] for p in w] for w in words],
                            model.sil_id, model.trans_self, 0.3)
        x = extractor.extract(load_audio(str(DATA / row["path"]), 16000))
        path, _ = viterbi(graph, scorer.log_likelihoods(x)[:, graph.pid])
        if path is None:
            raise ValueError(row["path"])
        groups = [indices.get(resolve(k, exact, left)[1], -1)
                  for w in words for k in contexts(w)]
        target = np.full(len(graph.pid), -1)
        target[graph.mandatory] = (3 * np.array(groups)[:, None] + np.arange(3)).ravel()
        states = target[path]
        keep = states >= 0
        yield x[keep], states[keep], graph.pid[path[keep]], len(x)


def accumulate(rows):
    model = AcousticModel.load(MODEL / "acoustic.npz")
    mapping = json.loads((OUT / "tying-map.json").read_text(encoding="utf8"))
    size = 3 * (len(mapping["exact"]) + len(mapping["left"]))
    sums = np.zeros((size, model.feat_cfg.feat_dim))
    counts = np.zeros(size, dtype=np.int64)
    total = 0
    for x, states, _, length in aligned_batches(rows, model):
        np.add.at(sums, states, x)
        counts += np.bincount(states, minlength=size)
        total += length
    return sums, counts, total


def main():
    rows = json.loads((DATA / "train.json").read_text(encoding="utf8"))
    with ProcessPoolExecutor(5) as pool:
        parts = list(pool.map(accumulate, [rows[i::5] for i in range(5)]))
    sums, counts, total = map(sum, zip(*parts))
    mapping = json.loads((OUT / "tying-map.json").read_text(encoding="utf8"))
    keys = sorted(mapping["exact"] + mapping["left"])
    source = MODEL / "acoustic.npz"
    model = AcousticModel.load(source)
    parents = [model.phone_to_id[k[1]] * 3 + j for k in keys for j in range(3)]
    centers = (model.weights[:, :, None] * model.means).sum(axis=1)
    # Shrink empirical offsets towards zero using 500 parent pseudo-frames.
    offsets = ((sums - counts[:, None] * centers[parents]) / (counts[:, None] + 500)).astype("f4")
    if (counts.min() < 500 or not np.isfinite(offsets).all() or
            not np.isfinite(model.vars).all() or not (model.vars > 0).all() or
            not (model.weights > 0).all() or not np.allclose(model.weights.sum(1), 1)):
        raise ValueError("Invalid context model")
    if total != json.loads((OUT / "summary.json").read_text())["frames"]:
        raise ValueError("Alignment frame count changed")
    np.savez_compressed(OUT / "mean-offsets.npz", version=1, keys=np.asarray(keys),
                        parent_states=parents, counts=counts, offsets=offsets,
                        parent_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    print(len(rows), total, counts.sum(), counts.min(), counts.max())


if __name__ == "__main__":
    main()
