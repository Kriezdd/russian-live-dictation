"""Measure the oracle WER and fixed two-hypothesis selection rules."""
import json

import numpy as np

from asr.metrics import edit_ops
from scripts.compare_score_components import OUT


def main():
    rows = json.loads((OUT / "rankings.json").read_text(encoding="utf8"))
    with np.load(OUT / "validation-paths.npz") as paths:
        frames = dict(zip(paths["audio"], paths["lengths"], strict=True))
    errors = []
    margins = []
    normalized = []
    totals = []
    words = 0
    for row in rows:
        ref, mono, tri = (text.split() for text in row["texts"])
        words += len(ref)
        errors.append([sum(edit_ops(ref, hyp)) for hyp in (mono, tri)])
        _, a, b = row["scores"]
        margin = b["acoustic"][1] - a["acoustic"][1]
        margins.append(margin)
        normalized.append(margin / frames[row["audio"]])
        totals.append(sum(b["total"]) - sum(a["total"]))
    errors = np.array(errors)
    delta = errors[:, 1] - errors[:, 0]
    selectors = dict(mono=np.zeros(len(rows)), tri=np.ones(len(rows)), oracle=delta < 0,
                     tri_acoustic=np.array(margins) > 0, equal_total=np.array(totals) > 0)
    report = dict(clips=len(rows), ref_words=words, rules={})
    for name, choice in selectors.items():
        n = int(errors[np.arange(len(rows)), choice.astype(int)].sum())
        report["rules"][name] = dict(errors=n, wer=n/words, tri_choices=int(choice.sum()))
    for name, values in (("acoustic_auc", margins), ("acoustic_per_frame_auc", normalized)):
        values = np.asarray(values)
        differences = values[delta < 0, None] - values[delta > 0]
        report[name] = float(np.mean((differences > 0) + 0.5 * (differences == 0)))
    for name, baseline in (("mono", "fallback"), ("tri", "triphone")):
        original = json.loads((OUT / f"validation-{baseline}.json").read_text())
        np.testing.assert_allclose(report["rules"][name]["wer"], original["wer"])
    result = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "pair-selection.json").write_text(result + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
