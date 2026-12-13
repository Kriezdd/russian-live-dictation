import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from asr.engines import create_engine
from asr.lm import OrderMix
from scripts.fit_orders import fit
from scripts.stress_probe import stress_index, MARKED
from scripts.stress_variants import reduced
from asr.g2p import g2p_word, VOWELS
from scripts.order_report import metrics


class Fixed:
    def logprob(self, word, history):
        return math.log({(): .1, ("b",): .3, ("a", "b"): .9}[tuple(history)])


class Tests(unittest.TestCase):
    def test_interpolation(self):
        lm = OrderMix(Fixed(), [.2,.3,.5])
        self.assertAlmostEqual(lm.logprob("x", ["z","a","b"]), math.log(.56))
        self.assertAlmostEqual(lm.logprob("x"), math.log(.1))
        for weights in ([.2,.3], [-1,1,1], [1,1,1], [1,0,float("nan")]):
            with self.assertRaises(ValueError):
                OrderMix(Fixed(), weights)

    def test_em(self):
        p = np.array([[.8,.1,.1]]*5+[[.1,.8,.1]]*3+[[.1,.1,.8]]*2)
        w = fit(p)
        np.testing.assert_allclose(p[[0,5,8]] @ w, [.5,.3,.2], atol=1e-6)
        with self.assertRaises(ValueError):
            fit(np.empty((0,3)))

    def test_paired_report(self):
        row = dict(reader="r", ref="а б", base="а", half="а б", orders="а б в",
                   seconds=1, base_sec=.2, half_sec=.3, orders_sec=.4)
        out = metrics([row], {"а"})
        self.assertEqual(out["oov"], 1)
        self.assertEqual(out["orders"]["sdi"], [0,0,1])
        self.assertEqual(out["half"]["delta_ci"], [-50.,-50.])
        self.assertEqual(out["base"]["wer"], 50.)

    def test_reduction(self):
        self.assertEqual(reduced("хорошО"), ("h", "a", "r", "a", "sh", "o"))
        for word in MARKED:
            original = g2p_word(word.lower())
            for a,b in zip(original, reduced(word), strict=True):
                if a != b:
                    self.assertEqual((a,b), ("o","a"))

    def test_stress_syllables(self):
        self.assertEqual(stress_index("хорошО"),2)
        self.assertEqual(stress_index("гОлос"),0)
        for word in MARKED:
            self.assertLess(stress_index(word),sum(ph in VOWELS for ph in g2p_word(word.lower())))
        for word in ("молоко","мОлокО"):
            with self.assertRaises(ValueError):
                stress_index(word)

    def test_model_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lm = root/"example.bin"
            cfg = root/"weights.json"
            lm.write_bytes(b"abc")
            cfg.write_text(json.dumps(dict(weights=[0,0,1], hashes=["",hashlib.sha256(b"abc").hexdigest()])))
            self.assertAlmostEqual(OrderMix.load(Fixed(),lm,cfg).logprob("x",["a","b"]),math.log(.9))
            lm.write_bytes(b"def")
            with self.assertRaises(ValueError):
                OrderMix.load(Fixed(),lm,cfg)
        for name in ("asr","vosk"):
            with self.assertRaises(ValueError):
                create_engine(name,lm_orders="invalid")


if __name__ == "__main__":
    unittest.main()
