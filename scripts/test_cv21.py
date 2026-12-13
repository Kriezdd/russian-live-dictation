import tempfile
import unittest
from pathlib import Path

import numpy as np

from asr.acoustic import AcousticModel
from asr.audio import write_wav
from asr.config import FeatureConfig, TrainConfig
from asr.train import train_acoustic


class Resume(unittest.TestCase):
    def test_interrupted_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = str(root/"sample.wav")
            write_wav(wav, np.random.default_rng(2).normal(0,.05,24000))
            items = [(wav,[["a","b"]])]
            def run(iters, initial=None, callback=None):
                return train_acoustic(items, ["sil","a","b"], FeatureConfig(),
                    TrainConfig(mixtures=[1],iters=[iters]),tmp,str(root/"out.npz"),
                    initial=initial, reuse_feats=True, log=lambda s:None, on_iteration=callback)
            control = run(3)
            def stop(model, i):
                if i == 1:
                    model.save(root/"intermediate.npz")
                    raise InterruptedError
            with self.assertRaises(InterruptedError):
                run(3, callback=stop)
            resumed = run(2, initial=AcousticModel.load(root/"intermediate.npz"))
            for attr in ("means","vars","trans_self","weights","cmn_prior"):
                np.testing.assert_array_equal(getattr(control, attr), getattr(resumed, attr))


if __name__ == "__main__":
    unittest.main()
