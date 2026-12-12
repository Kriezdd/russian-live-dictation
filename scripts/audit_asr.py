"""Run with python -m scripts.audit_asr from the pilot workspace."""
from pathlib import Path
from tempfile import TemporaryDirectory
import math

import numpy as np

from asr.acoustic import AcousticModel
from asr.align import build_graph, uniform_path, viterbi
from asr.audio import load_audio
from asr.cli import read_manifest
from asr.config import DecoderConfig, FeatureConfig, TrainConfig
from asr.decoder import LexiconTree, StreamingDecoder
from asr.g2p import Lexicon
from asr.features import FeatureExtractor
from asr.g2p import g2p_word
from asr.lm import PocketSphinxLM
from asr.train import train_acoustic


def check_training(paths):
    cfg = TrainConfig(mixtures=[1, 2], iters=[1, 1])
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        items = [(p, [["a"]]) for p in paths]
        for batch in (items, items, items[::-1]):
            model = train_acoustic(batch, ["sil", "a"], FeatureConfig(), cfg, tmp,
                                   str(work / "audit.npz"), log=lambda _: None, reuse_feats=True)
            saved = np.load(work / "feats/0000000.npy")
            expected = FeatureExtractor(model.feat_cfg, model.cmn_prior).extract(load_audio(batch[0][0], 16000))
            np.testing.assert_allclose(saved, expected, atol=1e-4)
            np.testing.assert_allclose(model.weights.sum(axis=1), 1)
            assert (model.vars > 0).all() and np.isfinite(model.means).all()
            assert ((model.trans_self > 0) & (model.trans_self < 1)).all()


def check_search():
    # Homophones share a leaf. The second word can reverse their ranking.
    class ExampleLM:
        def logprob(self, word, history):
            if word == "два":
                return -1
            if word == "три":
                return -10 if history[-1] == "один" else 0
            return 0

    lex = Lexicon()
    for word, phone in [("один", "a"), ("два", "a"), ("три", "b")]:
        lex.add(word, [phone])
    tree = LexiconTree(lex, {"a": 1, "b": 2}, 0, np.full(9, 0.5))
    decoder = StreamingDecoder(tree, ExampleLM(), DecoderConfig(lm_scale=1))
    scores = np.full((6, 9), -1000.0)
    scores[np.arange(6), np.arange(3, 9)] = 0
    decoder.advance(scores)
    assert decoder.finalize().text == "один три"
    decoder.cfg.histories = 2
    decoder.reset()
    decoder.advance(scores)
    assert decoder.finalize().text == "два три"


def main():
    am = AcousticModel.load("models/ru-gmm-tuned/acoustic.npz")
    fe = FeatureExtractor(am.feat_cfg, am.cmn_prior)
    entries = read_manifest("data/ruls-pilot/validation.tsv")
    maximum = 0
    for path, _ in entries:
        wave = load_audio(path, 16000)
        expected = fe.extract(wave)
        fe.reset()
        blocks = [fe.accept(wave[i:i+1600]) for i in range(0, len(wave), 1600)]
        actual = np.concatenate(blocks + [fe.flush()])
        assert expected.shape == actual.shape
        maximum = max(maximum, float(np.abs(expected - actual).max()))
    print("MFCC clips, max difference:", len(entries), maximum, flush=True)
    assert maximum < 0.001
    x = actual[:20].astype(float)
    delta = x[:, None, None, :] - am.means
    terms = np.log(am.weights) - 0.5 * (np.log(2*np.pi*am.vars) + delta**2/am.vars).sum(-1)
    error = np.max(np.abs(np.logaddexp.reduce(terms, axis=2) - am.scorer().log_likelihoods(x)))
    print("GMM maximum difference:", error)
    assert error < 0.001
    graph = build_graph([[1], [2]], 0, am.trans_self, 0.3)
    for length in range(6, 14):
        path = uniform_path(graph, length)
        assert set(graph.mandatory).issubset(path)
        assert set(zip(path[:-1], path[1:])).issubset(zip(graph.src, graph.dst))
    check_training([item[0] for item in entries[:2]])
    check_search()
    words = ["постой", "постой", "голубчик", "погоди"]
    ids = [[am.phone_to_id[p] for p in g2p_word(word)] for word in words]
    graph = build_graph(ids, am.sil_id, am.trans_self, 0.3)
    audio = next(p for p, text in entries if text == " ".join(words))
    scores = am.scorer().log_likelihoods(fe.extract(load_audio(audio, 16000)))
    path, _ = viterbi(graph, scores[:, graph.pid])
    for nodes in np.split(graph.mandatory, np.cumsum([len(w)*3 for w in ids])[:-1]):
        indices = np.flatnonzero(np.isin(path, nodes))
        print("Aligned frames:", indices[0], indices[-1])
    assert g2p_word("сердце")[0] == "sj"
    assert g2p_word("семьи")[-3:] == ["mj", "j", "i"]
    assert g2p_word("молоко") == ["m", "o", "l", "o", "k", "o"]
    lm = PocketSphinxLM("models/voxforge-ru/voxforge_ru.lm.bin")
    # Log10 entries and backoff weights from the pilot's exported ARPA.
    for words, score in [("<s> я", -2.5626), ("я </s>", -6.8633-0.6273),
                         ("потому что", -0.0848), ("потому что постой", -4.1907-0.6831-5.3314)]:
        tokens = words.split()
        assert abs(lm.logprob(tokens[-1], tokens[:-1]) / math.log(10) - score) < 0.001
    print("Training, G2P, LM: OK")


if __name__ == "__main__":
    main()
