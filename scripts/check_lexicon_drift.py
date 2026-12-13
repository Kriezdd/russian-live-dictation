"""Paired development check for outdated pronunciations. Never edit the control."""
from asr.audio import load_audio
from asr.g2p import g2p_word
from asr.metrics import wer, cer
from asr.model import ASRModel, recognize_waveform
from scripts.generalization import MODEL, LM, ROOT, read


def main():
    model = ASRModel.load(MODEL, LM)
    stale = {w for w, variants in model.lexicon.prons.items()
             if tuple(g2p_word(w)) not in variants}
    rows = [r for r in read(ROOT / "validation.json") if stale.intersection(r["text"].split())]
    print(sorted(stale), len(rows))
    refs = [r["text"] for r in rows]
    for mode in ("control", "append"):
        if mode == "append":
            model = ASRModel.load(MODEL, LM)
            for w in sorted(stale):
                model.lexicon.add(w, g2p_word(w))
        results = [recognize_waveform(model, load_audio(str(ROOT / r["path"]))) for r in rows]
        hyps = [r.text for r in results]
        print(mode, wer(refs, hyps), cer(refs, hyps), sum(r.proc_sec for r in results),
              sum(r.audio_sec for r in results))
        if mode == "control":
            old = hyps
        else:
            print("changed", sum(a != b for a, b in zip(old, hyps, strict=True)))


if __name__ == "__main__":
    main()
