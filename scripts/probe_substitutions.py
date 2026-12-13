"""Replace one wrong word at a time, leaving all other decoded words intact."""
from collections import Counter
from scripts.diagnose_capacity import MODEL, LM, ROOT, OUT, best, json, np
from asr.audio import load_audio
from asr.features import FeatureExtractor
from asr.metrics import edit_ops
from asr.model import ASRModel


def substitutions(ref, hyp):
    # Match edit_ops: ties prefer a diagonal step, then deletion, then insertion.
    d = [list(range(len(hyp)+1))]
    for i, a in enumerate(ref, 1):
        row = [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(d[-1][j-1]+(a != b), d[-1][j]+1, row[-1]+1))
        d.append(row)
    i, j = len(ref), len(hyp)
    while i or j:
        if i and j and d[i][j] == d[i-1][j-1]+(ref[i-1] != hyp[j-1]):
            i -= 1
            j -= 1
            if ref[i] != hyp[j]:
                yield i, j
        elif i and d[i][j] == d[i-1][j]+1:
            i -= 1
        else:
            j -= 1


def main():
    model = ASRModel.load(MODEL, lm_bin=LM)
    cases = []
    for r in json.loads((OUT/"scores.json").read_text(encoding="utf8")):
        if r["missing"]:
            continue
        ref, hyp = r["ref"].split(), r["hyp"].split()
        pairs = list(substitutions(ref, hyp))
        assert len(pairs) == edit_ops(ref, hyp)[0]
        wav = load_audio(str(ROOT/r["path"]), 16000)
        fe = FeatureExtractor(model.feat_cfg, model.acoustic.cmn_prior)
        blocks = [fe.accept(wav[i:i+1600]) for i in range(0,len(wav),1600)]
        blocks.append(fe.flush())
        frames = np.concatenate([model.scorer.log_likelihoods(x) for x in blocks if len(x)])
        for i, j in pairs:
            corrected = hyp[:j] + [ref[i]] + hyp[j+1:]
            alt = best(" ".join(corrected), frames, model)
            delta = {k: round(alt[k]-r["decoded"][k],2) for k in ("acoustic","lm","total")}
            corrupted = ref[:i] + [hyp[j]] + ref[i+1:]
            other = best(" ".join(corrupted), frames, model)
            clean = {k: round(r["reference"][k]-other[k],2) for k in delta}
            cases.append(dict(path=r["path"], ref_index=i, hyp_index=j, correct=ref[i],
                              wrong=hyp[j], clean_context=clean, **delta))
    print(len(cases), Counter((c["acoustic"] > 0, c["lm"] > 0) for c in cases),
          Counter(c["total"] > 0 for c in cases))
    (OUT/"substitutions.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2),
                                          encoding="utf8")


if __name__ == "__main__":
    main()
