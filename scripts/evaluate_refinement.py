"""Matched validation of optional pronunciations and continued GMM training."""
import argparse
import json
import shutil

from scripts.learn_pronunciations import REPORT
from scripts.refine_acoustic import BASE, OUT
from scripts.analyze_ruls_lexicons import ROOT, read
from asr.audio import load_audio
from asr.engines import recognize_with_engine
from asr.metrics import cer, edit_ops
from asr.model import ASRModel

RESULTS = ROOT / "refinement"
REFERENCE = ROOT / "expanded-lexicons/penalties/w6_p-10.tsv"
PACKAGE = OUT.with_name("ru-gmm-20h-32-variants")


def package():
    from asr.g2p import Lexicon
    lex = Lexicon.load(OUT / "lexicon.txt")
    for item in json.loads(REPORT.read_text(encoding="utf8")):
        lex.add(item["word"], item["phones"])
    cfg = json.loads((OUT / "config.json").read_text(encoding="utf8"))
    cfg["decoder"].update(histories=3, word_penalty=-10, lm_scale=6)
    PACKAGE.mkdir(exist_ok=True)
    shutil.copyfile(OUT / "acoustic.npz", PACKAGE / "acoustic.npz")
    lex.save(PACKAGE / "lexicon.txt")
    (PACKAGE / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    assert Lexicon.load(PACKAGE / "lexicon.txt").prons == lex.prons


def summarize(rows, baseline, expected=500):
    if len(baseline) != expected or [r[:2] for r in rows] != [r[:2] for r in baseline]:
        raise ValueError("Validation mismatch")
    refs, hyps = [], []
    s = d = i = better = worse = 0
    for (_, ref, hyp), (_, _, old) in zip(rows, baseline):
        refs.append(ref)
        hyps.append(hyp)
        sub, delete, insert = edit_ops(ref.split(), hyp.split())
        s += sub
        d += delete
        i += insert
        diff = sub + delete + insert - sum(edit_ops(ref.split(), old.split()))
        better += int(diff < 0)
        worse += int(diff > 0)
    return dict(clips=len(refs), cer=cer(refs, hyps), wer=(s+d+i)/sum(len(r.split()) for r in refs),
                substitutions=s, deletions=d, insertions=i, better=better, worse=worse)


def evaluate(mix, variants, continued=False):
    name = str(mix) + ("-continued" if continued else "-variants" if variants else "-base")
    folder = BASE if mix == 16 else OUT
    if continued:
        folder = PACKAGE.with_name(f"ru-gmm-20h-{mix}-continued")
    model = ASRModel.load(folder, lm_bin="models/voxforge-ru/voxforge_ru.lm.bin")
    if model.acoustic.n_mix != mix:
        raise ValueError("Wrong checkpoint")
    if variants:
        for item in json.loads(REPORT.read_text(encoding="utf8")):
            model.lexicon.add(item["word"], item["phones"])
    if len(model.lexicon) != 50000 or model.tree.skipped_prons:
        raise ValueError("Unexpected vocabulary or unsupported phones")
    model.decoder_cfg.histories = 3
    model.decoder_cfg.word_penalty = -10
    model.decoder_cfg.lm_scale = 6
    engine = model.recognizer()
    baseline = read(RESULTS / "32-variants.tsv" if continued else REFERENCE)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.tsv"
    elapsed = seconds = 0
    with path.open("w", encoding="utf8", buffering=1) as f:
        for audio, ref, _ in baseline:
            result = recognize_with_engine(engine, load_audio(str(ROOT / audio), 16000))
            print(audio, ref, result.text, sep="\t", file=f)
            elapsed += result.proc_sec
            seconds += result.audio_sec
    report = summarize(read(path), baseline)
    report.update(rtf=elapsed/seconds, audio_sec=seconds)
    print(name, report)
    path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mix", type=int, choices=(16, 32))
    parser.add_argument("--variants", action="store_true")
    parser.add_argument("--package", action="store_true", help="export 32-component variant bundle only")
    args = parser.parse_args()
    if args.package:
        if args.mix != 32 or not args.variants:
            parser.error("--package requires 32 --variants")
        package()
    else:
        evaluate(args.mix, args.variants)
