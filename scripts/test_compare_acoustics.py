import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import compare_acoustics as comparison


class AcousticComparisonTests(unittest.TestCase):
    def test_reader_bootstrap(self):
        rows = [dict(reader=i, ref="а б", base="а", candidate="а б") for i in range(12)]
        self.assertEqual(comparison.by_reader(rows), dict(
            better=12, worse=0, tied=0, delta_ci=[-50., -50.]))
        rows[1].update(reader=0, base="а б", candidate="а")
        self.assertEqual(comparison.by_reader(rows)["tied"], 1)

    def test_cv_sample(self):
        samples = [(i//4, "а "*(9 if i < 10 else 10), np.array([i])) for i in range(48)]
        comparison.validate("CV", samples)
        for replacement in [(1, samples[0][1], samples[0][2]), samples[1]]:
            with self.assertRaises(ValueError):
                comparison.validate("CV", [replacement, *samples[1:]])

    def test_completed_model(self):
        with TemporaryDirectory() as tmp, patch.object(comparison, "ROOT", Path(tmp)/"ruls"):
            root = Path(tmp)/"local-audit"
            model = root/"balanced-example"
            model.mkdir(parents=True)
            (root/"cv21").mkdir()
            manifest = json.dumps([dict(sha256="abc")])
            (root/"cv21/train-72000.json").write_text(manifest)
            (model/"train.json").write_text(manifest)
            (model/"acoustic.npz").write_bytes(b"final")
            with self.assertRaises(ValueError):
                comparison.cv_model()
            (model/"stage-64-5.npz").write_bytes(b"final")
            self.assertEqual(comparison.cv_model(), model)
            (model/"train.json").write_text("[]")
            with self.assertRaises(ValueError):
                comparison.cv_model()

    def test_cv21_overlap(self):
        import hashlib
        pcm = np.array([-32768, -1, 0, 32767], dtype="<i2")
        train = [dict(text="первый день", sha256=hashlib.sha256(pcm.tobytes()).hexdigest())]
        x = pcm.astype("f") / 32768
        comparison.check_train_overlap([("one", "другой день", -x)], train)
        with self.assertRaisesRegex(ValueError, "transcript"):
            comparison.check_train_overlap([("one", "Первый — день!", -x)], train)
        with self.assertRaisesRegex(ValueError, "Audio"):
            comparison.check_train_overlap([("one", "другой день", x)], train)
