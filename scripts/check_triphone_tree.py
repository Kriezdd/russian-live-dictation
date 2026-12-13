"""Verify word paths, state transitions and endings for all lexicon variants."""
from collections import defaultdict

import numpy as np

from asr.g2p import within_word_contexts
from asr.model import ASRModel
from scripts.triphone_inventory import MODEL, OUT


def main():
    model = ASRModel.load(MODEL, lm_bin="models/voxforge-ru/voxforge_ru.lm.bin",
                          context_offsets=OUT / "mean-offsets.npz")
    tree = model.tree
    root = tree.n_nodes + 1
    child = {(int(parent), int(state)): i for i, (parent, state) in enumerate(
        zip(tree.ent_src[:-1], tree.state_pid[::3][:-1]))}
    expected = defaultdict(set)
    parent = model.acoustic
    transitions = np.log(np.clip(parent.trans_self, 1e-4, 1 - 1e-4)).astype("f4")
    for word, variants in model.lexicon.prons.items():
        for pron in variants:
            node = root
            for left, ph, right in within_word_contexts(pron):
                state = model.context.first_state(left, ph, right)
                node = child[node, state]
                mono = parent.phone_to_id[ph] * 3
                if not np.array_equal(tree.lp_self[node*3:node*3+3], transitions[mono:mono+3]):
                    raise ValueError("Transition mismatch")
            expected[node].add(word)
    assert expected == {n: set(words) for n, words in zip(tree.we_nodes, tree.we_words)}
    np.testing.assert_equal(tree.state_pid[-3:], parent.sil_id * 3 + np.arange(3))
    assert tree.skipped_prons == 0
    print("Verified", len(model.lexicon), "words and", tree.n_nodes, "tree nodes")


if __name__ == "__main__":
    main()
