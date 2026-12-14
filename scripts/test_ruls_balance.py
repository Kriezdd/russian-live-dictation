import io
import unittest
from contextlib import redirect_stdout

from scripts.ruls_balance import summarize


class ReaderBalanceTests(unittest.TestCase):
    def test_paired_denominator(self):
        def sample(errors):
            return {tag: dict(sample_hash=tag, lengths=[1, 3], errors=errors)
                    for tag in ("C", "D")}
        results = [sample([1, 2]) for _ in range(5)] + [sample([0, 1])]
        with redirect_stdout(io.StringIO()) as output:
            summarize(results)
        self.assertEqual(output.getvalue().count("mean single WER 75.0 balanced minus mean (pp) -50.0"), 2)
        results[-1]["D"]["sample_hash"] = "changed"
        with self.assertRaises(ValueError):
            summarize(results)
        with self.assertRaises(ValueError):
            summarize(results[:-1])
