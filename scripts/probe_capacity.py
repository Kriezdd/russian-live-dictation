"""Validation diagnostics only. Never export the reference-enriched lexicon."""
import argparse
from scripts.diagnose_capacity import MODEL, LM, ROOT, OUT, SOURCE, read, json
from scripts.evaluate_refinement import summarize
from asr.audio import load_audio
from asr.engines import recognize_with_engine
from asr.g2p import g2p_word
from asr.model import ASRModel


def main(mode):
    model = ASRModel.load(MODEL, lm_bin=LM)
    rows = read(SOURCE)
    if mode == "oracle":
        missing = sorted({w for _, ref, _ in rows for w in ref.split() if w not in model.lexicon})
        for word in missing:
            model.lexicon.add(word, g2p_word(word))
        print("Diagnostic additions", len(missing), flush=True)
    else:
        rows = [r for r in rows if all(w in model.lexicon for w in r[1].split())]
        model.decoder_cfg.beam = 500
        model.decoder_cfg.max_word_ends = 200
        model.decoder_cfg.histories = 8
    engine = model.recognizer()
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{mode}.tsv"
    with path.open("w", encoding="utf8", buffering=1) as f:
        for audio, ref, _ in rows:
            hyp = recognize_with_engine(engine, load_audio(str(ROOT/audio),16000)).text
            print(audio, ref, hyp, sep="\t", file=f)
    report = summarize(read(path), rows, expected=500 if mode == "oracle" else 63)
    if mode == "oracle":
        report["added"] = len(missing)
    print(report)
    path.with_suffix(".json").write_text(json.dumps(report,indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["oracle", "wide"])
    main(parser.parse_args().mode)
