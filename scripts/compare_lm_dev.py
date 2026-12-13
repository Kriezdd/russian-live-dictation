"""Fixed 50/50 linear interpolation, no parameter search or evaluation on test."""
import math
import time
import argparse

from asr.audio import load_audio
from asr.engines import recognize_with_engine
from asr.lm import NGramLM
from asr.metrics import cer, wer, edit_ops
from asr.model import ASRModel
from scripts.generalization import ROOT, MODEL, LM, MIC, read, select


class Interpolation:
    def __init__(self, vox, train):
        self.vox = vox
        self.train = train
        self.words = set(train.vocab())

    def logprob(self, word, history):
        a = math.exp(self.vox.logprob(word, history))
        b = math.exp(self.train.logprob(word, history)) if word in self.words else 0
        return math.log(max(1e-12, .5*(a+b)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context-mic", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    offsets = ROOT/"20h/triphones/responsibility-offsets.npz" if args.context_mic else None
    model = ASRModel.load(MODEL, LM, offsets)
    mixture = Interpolation(model.lm, NGramLM.train(
        r["text"].split() for r in read(ROOT/"20h/train.json")))
    control = model.recognizer() if args.context_mic else None
    model.lm = mixture
    engine = model.recognizer()
    items = [] if args.context_mic else list(select(18))
    for tag in ("D" if args.context_mic else "DBC"):
        refs, base, hyps = [], [], []
        proc = audio = 0
        if tag == "D":
            inputs = []
            for row in read(MIC/"results.json")["recordings"]:
                x = load_audio(str(MIC.parent/row["wav"]))
                for p in row["phrases"]:
                    inputs.append((p["ref"], p["mono"], x[p["start"]:p["end"]]))
        else:
            inputs = []
            for i, (group, _, path, ref) in enumerate(items):
                if group == tag and i < 81:
                    r = read(ROOT.parent/"local-audit/corrected"/f"{i:04}.json")
                    assert r["file"] == str(path) and r["ref"] == ref
                    inputs.append((ref, r["hyp"], load_audio(str(path))))
        for ref, baseline, x in inputs:
            if control:
                baseline = recognize_with_engine(control, x).text
            result = recognize_with_engine(engine, x)
            refs.append(ref)
            base.append(baseline)
            hyps.append(result.text)
            proc += result.proc_sec
            audio += result.audio_sec
        print(tag, len(inputs), audio, proc/audio, time.perf_counter()-start)
        for system in (base, hyps):
            ops = [edit_ops(a.split(), b.split()) for a,b in zip(refs, system)]
            print(wer(refs, system), cer(refs, system), list(map(sum, zip(*ops))),
                  sum(r == h for r,h in zip(refs,system)), flush=True)


if __name__ == "__main__":
    main()
