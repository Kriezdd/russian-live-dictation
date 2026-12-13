"""One regularized shared-translation EM update from parent GMM responsibilities."""
from scripts.triphone_offsets import aligned_batches
from scripts.triphone_inventory import DATA, MODEL, OUT
from asr.context_acoustic import ContextAcoustics
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np


def accumulate(rows):
    context = ContextAcoustics(MODEL / "acoustic.npz", OUT / "mean-offsets.npz")
    model = context.parent
    precision = 1 / model.vars
    constant = np.log(model.weights) - 0.5 * np.log(model.vars).sum(axis=-1)
    numerator = np.zeros_like(context.offsets, dtype=float)
    denominator = np.zeros_like(numerator)
    counts = np.zeros(len(numerator), dtype=np.int64)
    total = 0
    for frames, tied, parent, length in aligned_batches(rows, model):
        np.testing.assert_array_equal(context.states[tied], parent)
        total += length
        counts += np.bincount(tied, minlength=len(counts))
        for start in range(0, len(frames), 64):
            part = slice(start, start + 64)
            ids = parent[part]
            residual = frames[part, None, :] - model.means[ids]
            inv = precision[ids]
            ll = constant[ids] - 0.5 * np.einsum("tmd,tmd,tmd->tm", residual, residual, inv)
            gamma = np.exp(ll - ll.max(1, keepdims=True))
            gamma /= gamma.sum(1, keepdims=True)
            np.add.at(numerator, tied[part], np.einsum("tm,tmd,tmd->td", gamma, inv, residual))
            np.add.at(denominator, tied[part], np.einsum("tm,tmd->td", gamma, inv))
    return numerator, denominator, counts, total


def main():
    rows = json.loads((DATA / "train.json").read_text(encoding="utf8"))
    with ProcessPoolExecutor(5) as pool:
        parts = list(pool.map(accumulate, [rows[i::5] for i in range(5)]))
    numerator, denominator, counts, total = map(sum, zip(*parts))
    with np.load(OUT / "mean-offsets.npz") as old:
        params = dict(old)
    np.testing.assert_array_equal(counts, params["counts"])
    assert total == json.loads((OUT / "summary.json").read_text())["frames"]
    assert np.all(denominator > 0)
    offsets = numerator / denominator * (counts / (counts + 500))[:, None]
    assert np.isfinite(offsets).all()
    params["offsets"] = offsets.astype("f4")
    np.savez_compressed(OUT / "responsibility-offsets.npz", **params)
    print(len(rows), total, counts.sum())


if __name__ == "__main__":
    main()
