from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.session_cmn import SessionMeans, decode, sessions


class SessionTests(unittest.TestCase):
    def test_pooled_frames_and_reader_isolation(self):
        prior = np.array([1., 3.])
        history = SessionMeans(prior, 2)
        history.observe("a", np.array([[2., 6.], [4., 8.]]))
        history.observe("a", np.array([[7., 10.]]))
        np.testing.assert_allclose(history.current("a"), [3., 6.])
        np.testing.assert_array_equal(history.current("b"), prior)
        history.observe("b", np.empty((0, 2)))
        self.assertNotIn("b", history.history)
        with self.assertRaises(ValueError):
            history.observe("b", np.array([[np.nan, 0.]]))

    def test_recording_boundaries(self):
        segment = dict(start=0, end=2)
        manifest = dict(recordings=[dict(phrases=[segment]), dict(phrases=[segment])])
        with patch("scripts.session_cmn.read", return_value=manifest):
            self.assertEqual(list(sessions("D", [1, 2])), [[1], [2]])
            manifest["recordings"][0]["phrases"].append(segment)
            with self.assertRaises(ValueError):
                list(sessions("D", [1, 2, 3]))

    def test_no_current_or_future_frames(self):
        def engine():
            return SimpleNamespace(fe=SimpleNamespace(
                cmn_prior=np.zeros(1), static_frames=lambda x: x[:, None]))

        def recognize(recognizer, signal):
            return SimpleNamespace(text=str(float(recognizer.fe.cmn_prior[0])), proc_sec=0.)

        model = SimpleNamespace(recognizer=engine, acoustic=SimpleNamespace(cmn_prior=np.zeros(1)),
                                feat_cfg=SimpleNamespace(cmn_prior_weight=1, sample_rate=16000))
        samples = [(reader, "ref", np.array([value])) for reader, value in
                   [("a", 2), ("b", 100), ("a", 7), ("a", 200)]]
        with patch("scripts.session_cmn.recognize_with_engine", side_effect=recognize):
            rows = decode(model, samples)
        self.assertEqual([r["adapted"] for r in rows], ["0.0", "0.0", "1.0", "3.0"])
        self.assertEqual([r["base"] for r in rows], ["0.0"]*4)
