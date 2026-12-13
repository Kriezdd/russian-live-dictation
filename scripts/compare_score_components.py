"""Decompose the score margin between two different validation hypotheses."""
import json
from pathlib import Path

import numpy as np

from asr.metrics import edit_ops

OUT = Path("data/ruls-pilot/20h/triphones")


def summarize(rows):
    differences = np.array([r["components"] for r in rows])
    mono, tri, lm, penalty = differences.T
    report = dict(clips=len(rows), error_change=sum(r["errors"] for r in rows),
                  mean_lm=float(lm.mean()), mean_penalty=float(penalty.mean()),
                  mean_acoustic_shift=float((tri - mono).mean()),
                  median_acoustic_shift=float(np.median(tri - mono)))
    for name, acoustic in (("mono", mono), ("tri", tri)):
        with_lm = acoustic + lm
        total = with_lm + penalty
        report[name] = dict(mean_acoustic=float(acoustic.mean()), mean_total=float(total.mean()),
                            tri_wins=[int((s > 0).sum()) for s in (acoustic, with_lm, total)],
                            lm_flips=int((np.sign(acoustic) != np.sign(with_lm)).sum()),
                            penalty_flips=int((np.sign(with_lm) != np.sign(total)).sum()),
                            combined_flips=int((np.sign(acoustic) != np.sign(total)).sum()))
    return report


def main():
    rows = json.loads((OUT / "rankings.json").read_text(encoding="utf8"))
    groups = {"more": [], "fewer": [], "equal": []}
    for row in rows:
        ref, m, t = row["texts"]
        if m == t:
            continue
        errors = sum(edit_ops(ref.split(), t.split())) - sum(edit_ops(ref.split(), m.split()))
        _, a, b = row["scores"]
        acoustic = np.subtract(b["acoustic"], a["acoustic"])
        lm = b["lm"] - a["lm"]
        penalty = b["penalty"] - a["penalty"]
        assert penalty == -10 * (len(t.split()) - len(m.split()))
        np.testing.assert_allclose(acoustic + lm + penalty, np.subtract(b["total"], a["total"]),
                                   atol=1e-8, rtol=0)
        group = "more" if errors > 0 else "fewer" if errors < 0 else "equal"
        groups[group].append(dict(errors=errors, components=[*acoustic, lm, penalty]))
    report = {k: summarize(v) for k, v in groups.items()}
    assert sum(v["clips"] for v in report.values()) == 496
    assert sum(v["error_change"] for v in report.values()) == 292
    result = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "score-components.json").write_text(result + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
