"""Summarize complete paired decodes. Keep texts inside the local cache."""
import argparse
import json
import numpy as np

from asr.metrics import edit_ops
from asr.g2p import Lexicon
from scripts.order_mix import MODEL, OUT, read, fingerprint_inputs


def metrics(rows, vocab, systems=("base", "orders", "half")):
    words = np.array([len(r["ref"].split()) for r in rows])
    chars = sum(len(r["ref"]) for r in rows)
    audio = sum(r["seconds"] for r in rows)
    report = dict(n=len(rows), words=int(words.sum()), audio=round(audio, 3),
                  oov=sum(w not in vocab for r in rows for w in r["ref"].split()))
    # Paired bootstrap, conditional on these readers, not an unseen-speaker interval.
    rng = np.random.default_rng(20261213)
    readers = np.array([r["reader"] for r in rows])
    indices = np.hstack([rng.choice(np.flatnonzero(readers == who),
                                    (10000, int((readers == who).sum())))
                         for who in np.unique(readers)])
    for key in systems:
        sdi = np.array([edit_ops(r["ref"].split(), r[key].split()) for r in rows])
        errors = sdi.sum(1)
        ce = sum(sum(edit_ops(r["ref"], r[key])) for r in rows)
        result = dict(wer=round(100*int(errors.sum())/int(words.sum()), 2),
                      cer=round(100*ce/chars, 2), sdi=sdi.sum(0).tolist(),
                      exact=int((errors == 0).sum()),
                      rtf=round(sum(r[key+"_sec"] for r in rows)/audio, 3))
        if key == "base":
            base = errors
        else:
            delta = errors-base
            boot = 100*delta[indices].sum(1)/words[indices].sum(1)
            result.update(better=int((delta<0).sum()), worse=int((delta>0).sum()),
                          delta_ci=np.percentile(boot, [2.5,97.5]).round(2).tolist())
        report[key] = result
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="+", choices=list("BCDE"))
    vocab = Lexicon.load(MODEL/"lexicon.txt")
    for tag in parser.parse_args().tags:
        files = sorted((OUT/tag).glob("*.json"))
        rows = [read(p) for p in files]
        if {r.get("version") for r in rows} != {fingerprint_inputs()}:
            raise ValueError(f"Incompatible checkpoints for {tag}")
        if len(rows) != {"D":16, "E":14}.get(tag, 54) or len(set(r["digest"] for r in rows)) != len(rows):
            raise ValueError(f"Missing or duplicate inputs in {tag}")
        groups = {"all":rows}
        if tag in "BC":
            groups.update(first=rows[:27], second=rows[27:])
        if tag == "B":
            for reader in sorted(set(r["reader"] for r in rows)):
                groups[reader] = [r for r in rows if r["reader"] == reader]
        report = {name:metrics(group, vocab) for name,group in groups.items()}
        (OUT/f"{tag}.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        print(tag, json.dumps(report))


if __name__ == "__main__":
    main()
