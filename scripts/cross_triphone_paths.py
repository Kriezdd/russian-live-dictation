"""Cross-score two reference Viterbi paths with identical graph transitions."""
from scripts.triphone_inventory import (DATA, MODEL, OUT, FeatureExtractor, build_graph,
                                        contexts, load_audio, normalize_text, phones, viterbi)
from copy import copy
import json

import numpy as np

from asr.acoustic import GMMScorer
from asr.context_acoustic import ContextAcoustics


def context_emissions(x, target, context):
    unique, index = np.unique(target, return_inverse=True)
    parent = context.parent
    subset = copy(parent)
    ids = unique.copy()
    adapted = ids >= parent.n_pstates
    offsets = ids[adapted] - parent.n_pstates
    ids[adapted] = context.states[offsets]
    subset.weights = parent.weights[ids]
    subset.vars = parent.vars[ids]
    subset.means = parent.means[ids]
    subset.means[adapted] += context.offsets[offsets, None, :]
    return GMMScorer(subset).log_likelihoods(x)[:, index]


def main():
    context = ContextAcoustics(MODEL / "acoustic.npz", OUT / "mean-offsets.npz")
    parent = context.parent
    ids = parent.phone_to_id
    extractor = FeatureExtractor(parent.feat_cfg, parent.cmn_prior)
    scorer = parent.scorer()
    acoustic = np.zeros((2, 2))
    joint = np.zeros_like(acoustic)
    changed = frames = wins = 0
    paths = [[], []]
    clips = []
    lengths = []
    for line in (DATA.parent / "validation.tsv").read_text(encoding="utf8").splitlines():
        audio, ref = line.split("\t")
        words = [phones(w) for w in normalize_text(ref)]
        graph = build_graph([[ids[p] for p in w] for w in words],
                            parent.sil_id, parent.trans_self, 0.3)
        x = extractor.extract(load_audio(str(DATA.parent / audio), 16000))
        first = [context.first_state(*key) for w in words for key in contexts(w)]
        target = graph.pid.copy()
        target[graph.mandatory] = (np.asarray(first)[:, None] + np.arange(3)).ravel()
        emit = [scorer.log_likelihoods(x)[:, graph.pid], context_emissions(x, target, context)]
        arcs = dict(zip(zip(graph.src, graph.dst), graph.lp))
        scores = np.zeros((2, 2))
        for j, e in enumerate(emit):
            path, best = viterbi(graph, e)
            if path is None:
                raise ValueError(audio)
            paths[j].append(path.astype(np.int32))
            transition = graph.init_lp[path[0]] + sum(arcs[a,b] for a,b in zip(path, path[1:]))
            for i, matrix in enumerate(emit):
                emission = matrix[np.arange(len(x)), path].sum(dtype=float)
                acoustic[i,j] += emission
                scores[i,j] = emission + transition
            np.testing.assert_allclose(scores[j,j], best, rtol=0, atol=1e-6)
        if np.any(scores.diagonal() + 1e-6 < scores[:, ::-1].diagonal()):
            raise ValueError("Suboptimal own path: " + audio)
        joint += scores
        wins += int(scores[1,1] > scores[0,0])
        changed += np.count_nonzero(paths[0][-1] != paths[1][-1])
        frames += len(x)
        clips.append(audio)
        lengths.append(len(x))
    previous = json.loads((OUT / "fixed-path-validation.json").read_text())
    assert len(clips) == previous["clips"] and frames == previous["frames"]
    np.testing.assert_allclose(acoustic[:,0] / frames, [previous["mono_per_frame"],
                               previous["triphone_per_frame"]], rtol=0, atol=0.001)
    np.savez_compressed(OUT / "validation-paths.npz", audio=clips, lengths=lengths,
                        mono=np.concatenate(paths[0]), triphone=np.concatenate(paths[1]))
    report = dict(clips=len(clips), frames=frames, changed_frames=int(changed),
                  triphone_own_path_wins=wins, model_rows=["mono", "triphone"],
                  path_columns=["mono", "triphone"], acoustic_per_frame=(acoustic/frames).tolist(),
                  joint_per_frame=(joint/frames).tolist())
    result = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "cross-path-validation.json").write_text(result+"\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
