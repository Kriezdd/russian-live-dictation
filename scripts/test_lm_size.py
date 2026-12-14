import hashlib
import unittest

import numpy as np

from scripts.lm_size import check_splits, coverage, pair


class LanguageDataTests(unittest.TestCase):
    def test_nested_disjoint_training(self):
        row = dict(speaker="a", sha256="1", text="да", source="1.wav")
        held = dict(speaker="b", sha256="2", text="нет", source="2.wav")
        check_splits([row], [row], [held], ["нет"])
        for key in row:
            changed = dict(held, **{key: row[key]})
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_splits([row], [row], [changed], [changed["text"]])
        with self.assertRaises(ValueError):
            check_splits([row], [dict(row, text="другое")], [held], [])

    def test_coverage(self):
        train = [{"text": "два три"}, {"text": "один"}]
        self.assertEqual(coverage(train, ["один два три", "два три", "нет"]),
                         {1: [5, 6], 2: [2, 3], 3: [0, 1]})

    def test_same_pcm_and_reference(self):
        x = np.zeros(160, dtype=np.float32)
        out = ("a", "да", hashlib.sha256(x.tobytes()).hexdigest(), "нет", .1)
        samples = [("a", "да", x)]
        report = pair(samples, {"base": [out]})
        self.assertEqual(report[0]["base"], "нет")
        self.assertEqual(report[0]["seconds"], .01)
        for batch in ([], [("b", "да", x)], [("a", "нет", x)], [("a", "да", x+1)]):
            with self.assertRaises(ValueError):
                pair(batch, {"base": [out]})
