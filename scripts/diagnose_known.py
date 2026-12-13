"""Score references and decoded paths on fully covered validation phrases."""
import json
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

from asr.audio import load_audio
from asr.metrics import cer, wer
from asr.model import ASRModel
from scripts.analyze_ruls_lexicons import OUT, ROOT, read
from scripts.diagnose_ruls_phrases import forced


def main():
    model = ASRModel.load("models/ru-gmm-20h-16-50000", lm_bin="models/voxforge-ru/voxforge_ru.lm.bin")
    model.decoder_cfg.word_penalty = -10
    model.decoder_cfg.histories = 3
    groups = {"known": [], "oov": []}
    scores = {}
    for path, ref, hyp in read(OUT / "penalties/w6_p-10.tsv"):
        known = all(w in model.lexicon for w in ref.split())
        groups["known" if known else "oov"].append((ref, hyp))
        if not known:
            continue
        wav = load_audio(str(ROOT / path), 16000)
        fe = model.recognizer().fe
        blocks = [fe.accept(wav[i:i+1600]) for i in range(0, len(wav), 1600)]
        blocks.append(fe.flush())
        frames = np.concatenate([model.scorer.log_likelihoods(x) for x in blocks if len(x)])
        scores[path] = dict(ref=ref, hyp=hyp, reference=forced(ref, frames, model),
                            decoded=forced(hyp, frames, model))
    stats = {}
    for name, pairs in groups.items():
        refs, hyps = zip(*pairs)
        stats[name] = dict(clips=len(pairs), cer=cer(refs, hyps), wer=wer(refs, hyps),
                           exact=sum(a == b for a, b in pairs))
    columns = ["emissions", "acoustic_with_transitions", "scaled_lm", "total"]
    wins = {k: sum(v["reference"][i] > v["decoded"][i] for v in scores.values())
            for i, k in enumerate(columns)}
    print(stats, wins)
    report = dict(stats=stats, reference_wins=wins, columns=columns, scores=scores)
    (OUT / "known.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                               allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
