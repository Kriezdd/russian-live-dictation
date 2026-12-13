"""Check every fitted state against the train inventory and reference GMM scores."""
import csv

import numpy as np

from asr.acoustic import comp_loglik, logsumexp
from asr.context_acoustic import ContextAcoustics
from scripts.triphone_inventory import MODEL, OUT


def main():
    archive = OUT / "mean-offsets.npz"
    model = ContextAcoustics(MODEL / "acoustic.npz", archive)
    parent = model.parent
    with np.load(archive) as data:
        counts = data["counts"]
    reconstructed = np.zeros_like(counts)
    with (OUT / "inventory.tsv").open(encoding="utf8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            state = model.first_state(row["left"], row["center"], row["right"])
            if state >= parent.n_pstates:
                start = state - parent.n_pstates
                reconstructed[start:start + 3] += [int(row[f"s{i}"]) for i in range(3)]
    np.testing.assert_array_equal(reconstructed, counts)
    x = np.zeros((1, parent.feat_cfg.feat_dim), dtype="f4")
    scores = model.scorer().log_likelihoods(x)
    np.testing.assert_allclose(scores[:, :parent.n_pstates],
                               parent.scorer().log_likelihoods(x), atol=0.001)
    for start in range(0, len(counts), 64):
        part = slice(start, start + 64)
        states = model.states[part]
        direct = logsumexp(comp_loglik(x, parent.weights[states],
                            parent.means[states] + model.offsets[part, None, :],
                            parent.vars[states]))
        np.testing.assert_allclose(scores[:, parent.n_pstates:][:, part], direct, atol=0.001)
    print("Checked states:", scores.size)


if __name__ == "__main__":
    main()
