"""Load the experimental triphone mean offsets alongside their monophone parent."""
import hashlib

import numpy as np

from .acoustic import AcousticModel, GMMScorer


class ContextAcoustics:
    def __init__(self, parent_path, offset_path):
        parent = AcousticModel.load(parent_path)
        with np.load(offset_path, allow_pickle=False) as data:
            with open(parent_path, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            if int(data["version"]) != 1 or str(data["parent_sha256"]) != digest:
                raise ValueError("Incompatible context offsets or parent model")
            keys = list(map(tuple, data["keys"]))
            states = data["parent_states"]
            offsets = data["offsets"]
        ids = parent.phone_to_id
        expected = [ids[k[1]] * 3 + i for k in keys for i in range(3)]
        if (len(keys) != len(set(keys)) or not np.array_equal(states, expected)
                or offsets.shape != (len(states), parent.feat_cfg.feat_dim)
                or not np.isfinite(offsets).all()):
            raise ValueError("Invalid context state table")
        self.parent = parent
        self.groups = {k: parent.n_pstates + i * 3 for i, k in enumerate(keys)}
        self.ids = ids
        self.states = states
        self.offsets = offsets

    def first_state(self, left, center, right):
        return self.groups.get((left, center, right),
                               self.groups.get((left, center, "*"), self.ids[center] * 3))

    def scorer(self):
        from copy import copy
        acoustic = copy(self.parent)
        states = self.states
        acoustic.weights = np.concatenate((acoustic.weights, acoustic.weights[states]))
        acoustic.vars = np.concatenate((acoustic.vars, acoustic.vars[states]))
        acoustic.means = np.concatenate((acoustic.means,
                                         acoustic.means[states] + self.offsets[:, None, :]))
        return GMMScorer(acoustic)
