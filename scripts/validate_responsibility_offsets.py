"""Score original and posterior-weighted offsets on both saved validation paths."""
from scripts.diagnose_triphone_paths import aligned_scores
from scripts.triphone_inventory import (DATA, MODEL, OUT, FeatureExtractor, build_graph,
                                        contexts, load_audio, normalize_text, phones)
from asr.context_acoustic import ContextAcoustics
import json

import numpy as np


def main():
    contexts_models = [ContextAcoustics(MODEL / "acoustic.npz", OUT / file)
                       for file in ("mean-offsets.npz", "responsibility-offsets.npz")]
    old, new = contexts_models
    assert old.groups == new.groups
    parent = old.parent
    ids = parent.phone_to_id
    fe = FeatureExtractor(parent.feat_cfg, parent.cmn_prior)
    with np.load(OUT / "validation-paths.npz") as saved:
        paths = dict(saved)
    manifest = (DATA.parent / "validation.tsv").read_text(encoding="utf8").splitlines()
    sums = np.zeros((2, 3))
    wins = np.zeros(2, dtype=int)
    start = 0
    for line, audio, length in zip(manifest, paths["audio"], paths["lengths"], strict=True):
        name, ref = line.split("\t")
        assert name == audio
        x = fe.extract(load_audio(str(DATA.parent / name), 16000))
        assert len(x) == length
        words = [phones(w) for w in normalize_text(ref)]
        graph = build_graph([[ids[p] for p in w] for w in words], parent.sil_id, parent.trans_self, 0.3)
        target = graph.pid.copy()
        first = [old.first_state(*k) for w in words for k in contexts(w)]
        target[graph.mandatory] = (np.asarray(first)[:, None] + np.arange(3)).ravel()
        for j, key in enumerate(("mono", "triphone")):
            path = paths[key][start:start + length]
            states = graph.pid[path]
            indices = target[path] - parent.n_pstates
            keep = indices >= 0
            scores = [aligned_scores(x, states, parent).sum()]
            for model in contexts_models:
                shifted = x.astype(float)
                shifted[keep] -= model.offsets[indices[keep]]
                scores.append(aligned_scores(shifted, states, parent).sum())
            sums[j] += scores
            wins[j] += scores[2] > scores[1]
        start += length
    averages = sums / start
    prior = json.loads((OUT / "cross-path-validation.json").read_text())
    assert start == prior["frames"] and len(manifest) == prior["clips"]
    np.testing.assert_allclose(averages[:, :2].T, prior["acoustic_per_frame"], rtol=0, atol=0.001)
    report = dict(frames=int(start), clips=len(manifest), path_rows=["mono", "previous_triphone"],
                  model_columns=["mono", "previous_offsets", "responsibility_offsets"],
                  emission_per_frame=averages.tolist(), improved_vs_previous_clips=wins.tolist())
    result = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "responsibility-validation.json").write_text(result + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
