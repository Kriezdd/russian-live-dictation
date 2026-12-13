"""Synthetic segment boundary checks, independent of recognition quality."""
import unittest
import numpy as np

from asr.endpoint import Segmenter


def replay(lengths, tail=None, limit=30):
    seg = Segmenter(short_tail_ms=tail, max_utt_s=limit)
    levels = (np.arange(len(lengths)) % 2) * 0.1
    wave = np.repeat(levels, lengths).astype("f").repeat(seg.fl)
    events = seg.push(wave) + seg.flush()
    return np.concatenate([x for _, x in events if x is not None])


class TailTest(unittest.TestCase):
    def test_short(self):
        seq = [10, 12, 40]
        np.testing.assert_array_equal(replay(seq, 320), replay(seq)[:-24*320])

    def test_keep_audio(self):
        for seq, limit in [([10, 12, 25], 30), ([10, 12, 25, 15, 40], 30),
                           ([10, 12, 40], 0.9), ([10, 60, 40], 30)]:
            np.testing.assert_array_equal(replay(seq, 320, limit), replay(seq, None, limit))
