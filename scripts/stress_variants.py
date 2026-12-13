"""Lexicon-only trial. Keep every original pronunciation and all GMM states."""
import argparse
import hashlib
import time

from asr.engines import recognize_with_engine
from asr.g2p import VOWELS, g2p_word
from asr.model import ASRModel
from scripts.order_mix import LM, MODEL, OUT, fingerprint_inputs, inputs, read
from scripts.order_report import metrics
from scripts.stress_probe import MARKED, stress_index


def reduced(marked):
    seq = g2p_word(marked.lower())
    stress = stress_index(marked)
    syllable = -1
    for i, p in enumerate(seq):
        if p in VOWELS:
            syllable += 1
        if p == "o" and syllable != stress:
            seq[i] = "a"
    return tuple(seq)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=["C","E","D"])
    tag = parser.parse_args().tag
    start = time.perf_counter()
    model = ASRModel.load(MODEL, LM)
    added = set()
    for marked in MARKED:
        word = marked.lower()
        if word in model.lexicon and reduced(marked) not in model.lexicon.prons[word]:
            added.add(word)
            model.lexicon.add(word, reduced(marked))
    engine = model.recognizer()
    version = fingerprint_inputs()
    rows = []
    affected = []
    for i, (reader,ref,x) in enumerate(inputs(tag)):
        base = read(OUT/tag/f"{i:03}.json")
        if (base["version"] != version or base["ref"] != ref or base["reader"] != reader or
                base["digest"] != hashlib.sha256(x.tobytes()).hexdigest()):
            raise ValueError(i)
        result = recognize_with_engine(engine, x)
        row = dict(base, reduced=result.text, reduced_sec=result.proc_sec)
        rows.append(row)
        if added.intersection(ref.split()):
            affected.append(row)
        if i%10 == 0:
            print(i, time.perf_counter()-start, flush=True)
    print(tag, "added", len(added))
    for group in (rows, affected):
        if group:
            print(metrics(group,model.lexicon,("base","reduced")))
    print("elapsed",time.perf_counter()-start)


if __name__ == "__main__":
    main()
