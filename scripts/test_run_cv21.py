import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

from scripts import run_cv21 as job
from scripts import compare_acoustics as paired


class RunCV21Tests(unittest.TestCase):
    def test_frozen_manifest(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"train.json"
            path.write_bytes(b"[]")
            with patch.object(job, "TRAIN_SHA", hashlib.sha256(b"[]").hexdigest()):
                job.check_manifest(path)
                path.write_bytes(b"[{}]")
                with self.assertRaises(ValueError):
                    job.check_manifest(path)

    def test_interrupted_export(self):
        with TemporaryDirectory() as tmp, patch.object(paired, "ROOT", Path(tmp)/"ruls"):
            root = Path(tmp)/"local-audit"
            (root/"cv21").mkdir(parents=True)
            data = '[{"sha256":"a"}]'
            (root/"cv21/train-72000.json").write_text(data)
            for suffix in ("a", "b"):
                folder = root/("balanced-"+suffix)
                folder.mkdir()
                (folder/"train.json").write_text(data)
                (folder/"stage-64-5.npz").write_bytes(b"stage")
                if suffix == "a":
                    self.assertIsNone(paired.cv_model(allow_missing=True))
                (folder/"acoustic.npz").write_bytes(b"stage")
            with self.assertRaises(ValueError):
                paired.cv_model(allow_missing=True)

    def test_resume_and_reuse(self):
        with (patch.object(job, "run") as run, patch.object(job, "check_manifest"),
              patch.object(job, "read", return_value=[{"path":"validation.wav"}]),
              patch.object(Path, "is_file", return_value=True),
              patch.object(Path, "exists", return_value=True),
              patch.object(paired, "cv_model", side_effect=[None, Path("model"), Path("model")])):
            job.main()
            job.main()
            self.assertEqual(run.call_args_list, [
                call("diversity_pilot", "--full", "--manifest", str(job.DATA/"train-72000.json")),
                *[call("fetch_order_dev", "E"), call("compare_acoustics", "cv21", "C", "E", "CV")]*2])
