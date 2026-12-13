"""Measure how often new dictionary entries are actually recovered on validation."""
import json
from collections import Counter
from pathlib import Path

from asr.g2p import Lexicon
from asr.metrics import edit_ops

ROOT = Path("data/ruls-pilot")
OUT = ROOT / "expanded-lexicons"


def read(path):
    return [line.split("\t") for line in path.read_text(encoding="utf8").splitlines()]


def main():
    base = read(ROOT / "20h/validation-16.tsv")
    if len(base) != 500 or read(OUT / "12000.tsv") != base:
        raise ValueError("12k replay differs from the previous 500 validation hypotheses")
    original = Lexicon.load("models/ru-gmm-20h-16/lexicon.txt")
    results = []
    for size in (25000, 50000):
        lex = Lexicon.load(f"models/ru-gmm-20h-16-{size}/lexicon.txt")
        counts = Counter()
        for old, new in zip(base, read(OUT / f"{size}.tsv"), strict=True):
            path, ref, before = old
            if new[:2] != [path, ref]:
                raise ValueError(f"Validation mismatch at {path}")
            after = new[2].split()
            words = ref.split()
            gained = Counter(w for w in words if w not in original and w in lex)
            counts["newly_covered"] += sum(gained.values())
            counts["present_in_hypothesis"] += sum((gained & Counter(after)).values())
            previous = sum(edit_ops(words, before.split()))
            s, d, i = edit_ops(words, after)
            counts.update(substitutions=s, deletions=d, insertions=i)
            delta = s + d + i - previous
            counts["better" if delta < 0 else "worse" if delta > 0 else "equal"] += 1
            group = "with_new_words" if gained else "without_new_words"
            counts[group + "_clips"] += 1
            counts[group + "_error_delta"] += delta
        results.append(dict(size=size, **counts))
    print(results)
    (OUT / "paired.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
