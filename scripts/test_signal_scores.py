"""Numerical regression tests. No external speech data needed."""
import math
import unittest

import numpy as np

from asr.acoustic import AcousticModel, comp_loglik, logsumexp
from asr.align import build_graph, viterbi
from asr.audio import StreamResampler, resample, to_float32
from asr.config import DecoderConfig, FeatureConfig, TrainConfig
from asr.decoder import LexiconTree, StreamingDecoder
from asr.endpoint import Segmenter
from asr.features import FeatureExtractor
from asr.g2p import Lexicon, g2p_word
from asr.lm import EOS
from asr.train import Stats, _process_utt, update_model


class LM:
    def logprob(self, word, history):
        return -5 if word == EOS and history[-1] == "а" else -1


def decoder():
    lex = Lexicon()
    lex.add("а", ["a"])
    lex.add("б", ["b"])
    tr = LexiconTree(lex, {"a": 1, "b": 2}, 0, np.full(9, .5))
    return StreamingDecoder(tr, LM(), DecoderConfig(histories=3, lm_scale=2, word_penalty=-3))


class Audit(unittest.TestCase):
    def test_tail(self):
        seg = Segmenter(min_speech_s=.04)
        audio = np.r_[np.zeros(5*seg.fl), np.full(5*seg.fl+73, .125)].astype("f")
        events = seg.push(audio) + seg.flush()
        np.testing.assert_array_equal(np.concatenate([x for _, x in events if x is not None]), audio)
        self.assertFalse(seg.flush())

    def test_resampling(self):
        for rate in (8000, 16000, 22050, 44100, 48000):
            x = np.random.default_rng(17).standard_normal(rate+17).astype("f")
            for size in (97, 1600, 4096):
                stream = StreamResampler(rate, 16000)
                y = [stream.process(x[i:i+size]) for i in range(0, len(x), size)]
                np.testing.assert_allclose(np.concatenate(y+[stream.flush()]),
                                           resample(x, rate, 16000), atol=2e-6)
                self.assertEqual(len(stream.flush()), 0)

    def test_features(self):
        rng = np.random.default_rng(13)
        prior = rng.normal(size=13)
        f = FeatureExtractor(FeatureConfig(), prior)
        x = to_float32(rng.integers(-32768, 32768, 51017, dtype=np.int16))
        for size in (0, 399, 400, 559, 560, 2400, len(x)):
            y = f.extract(x[:size])
            self.assertEqual(len(y), max(0, 1+(size-400)//160))
            f.reset()
            blocks = [f.accept(x[i:min(size, i+127)]) for i in range(0, size, 127)]
            np.testing.assert_allclose(y, np.concatenate(blocks+[f.flush()]), atol=.0002)
            self.assertFalse(len(f.flush()))
        raw = f.static_frames(x)
        static = []
        for i, frame in enumerate(raw):
            window = raw[max(0, i-299):i+1]
            static.append(frame-(window.sum(0)+100*prior)/(len(window)+100))
        def delta(z):
            return sum(d*(z[2+d:len(z)-2+d]-z[2-d:len(z)-2-d]) for d in (1, 2))/10
        d = delta(np.pad(static, ((4, 4), (0, 0)), mode="edge"))
        np.testing.assert_allclose(y, np.hstack([static, d[2:-2], delta(d)]), atol=.0002)

    def test_statistics(self):
        rng = np.random.default_rng(32)
        am = AcousticModel(["sil", "a"], FeatureConfig(), 2)
        am.means = rng.normal(size=am.means.shape)
        am.vars = np.exp(rng.normal(size=am.vars.shape))
        am.weights[:] = [.2, .8]
        x = rng.normal(size=(3, 39))
        ll = np.log(am.weights)-.5*(np.log(2*np.pi*am.vars) +
              (x[:, None, None]-am.means)**2/am.vars).sum(-1)
        np.testing.assert_allclose(comp_loglik(x, am.weights, am.means, am.vars), ll)
        target = np.logaddexp.reduce(ll, axis=2)
        np.testing.assert_allclose(am.scorer().log_likelihoods(x), target, atol=.0001)
        np.testing.assert_allclose(logsumexp(ll-5000), target-5000)
        stats = Stats(6, 2, 39)
        cfg = TrainConfig(min_comp_occ=0)
        _process_utt(x, [[1]], dict(vars(am), sil_id=0), cfg, stats, False)
        resp = np.exp(ll[np.arange(3), np.arange(3, 6)]-target[np.arange(3), np.arange(3, 6), None])
        np.testing.assert_allclose(stats.occ[3:], resp)
        np.testing.assert_allclose(stats.sx[3:], resp[..., None]*x[:, None])
        np.testing.assert_allclose(stats.sxx[3:], resp[..., None]*x[:, None]**2)
        np.testing.assert_array_equal(stats.n_fwd, [0, 0, 0, 1, 1, 0])
        update_model(am, stats, cfg, np.ones(39))
        np.testing.assert_allclose(am.weights.sum(1), 1)
        self.assertTrue((am.vars[3:] >= cfg.var_floor_ratio).all())

    def test_path(self):
        dec = decoder()
        g = build_graph([[1], [2]], 0, np.full(9, .5), .3)
        for n in (0, 5):
            self.assertIsNone(viterbi(g, np.zeros((n, len(g.pid))))[0])
        for middle in ([], [0, 1, 2]):
            ids = [3, 4, 5] + middle + [6, 7, 8]
            x = np.full((len(ids), 9), -1000.)
            x[np.arange(len(ids)), ids] = -7
            path, score = viterbi(g, x[:, g.pid])
            np.testing.assert_array_equal(g.pid[path], ids)
            dec.reset()
            dec.advance(x)
            h = dec.finalize()
            self.assertEqual(h.words, ["а", "б"])
            self.assertEqual(h.end_frames, [3, len(ids)])
            self.assertAlmostEqual(h.score, score+math.log(.7*.5)-6-6, places=4)

    def test_eos_before_selection(self):
        dec = decoder()
        dec.t = 8
        i = dec.tree.sil_node*3
        dec.d[i:i+2] = [0, -1]
        dec.bp[i:i+2] = [dec._new_record("а", -1, 7), dec._new_record("б", -1, 6)]
        self.assertEqual(dec.finalize().text, "б")
        dec.reset()
        self.assertFalse(dec.finalize().words)

    def test_phonetics(self):
        self.assertEqual(g2p_word("дуб")[-1], "p")
        self.assertEqual(g2p_word("семьи")[-3:], ["mj", "j", "i"])
        self.assertEqual(g2p_word("сказка")[3], "s")
        self.assertNotEqual(g2p_word("ел"), g2p_word("ёл"))


if __name__ == "__main__":
    unittest.main()
