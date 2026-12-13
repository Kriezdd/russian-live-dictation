"""Small, nested five-vs-fifty reader experiment. No test split or LM."""
from collections import Counter
import json
import random
import time

from scripts.cv21 import DATA
from scripts.diversity_pilot import choose
from scripts.generalization import ROOT, MODEL, read
from scripts.phone_confusions import analyze
from asr.acoustic import AcousticModel
from asr.config import TrainConfig
from asr.g2p import all_phones, g2p_word
from asr.train import train_acoustic


def main():
    source = read(DATA/"train-72000.json")
    held = read(ROOT/"validation.json")+read(ROOT/"test.json")
    durations = Counter()
    for r in source:
        durations[r["speaker"]] += r["seconds"]
    eligible = sorted(k for k,v in durations.items() if v >= 200)
    if len(eligible) < 50:
        raise ValueError(len(eligible))
    print("eligible",len(eligible))
    cfg = AcousticModel.load(MODEL/"acoustic.npz").feat_cfg
    rng = random.Random(20261213)
    rng.shuffle(eligible)
    for trial in range(3):
        speakers = eligible[trial*50:trial*50+50]
        if len(speakers) != 50:
            raise ValueError("Need 150 different speakers")
        for n in (5,50):
            start = time.perf_counter()
            subset = [dict(r,path=str((DATA/r["path"]).resolve())) for r in source
                      if r["speaker"] in speakers[:n]]
            out = DATA/f"pilot-{trial}-{n}"
            out.mkdir(exist_ok=True)
            manifest = out/"pool.json"
            manifest.write_text(json.dumps(subset),encoding="utf8")
            rows, used = choose(manifest,900,n,900/n+12,held)
            payload = json.dumps(rows,sort_keys=True)
            selected = out/"selected.json"
            if selected.exists() and selected.read_text(encoding="utf8") != payload:
                raise ValueError("Changed sample")
            selected.write_text(payload,encoding="utf8")
            print("trial, readers, clips, seconds, min/max",trial,n,len(rows),
                  sum(used.values()),min(used.values()),max(used.values()),flush=True)
            items = [(r["path"],[g2p_word(w) for w in r["text"].split()]) for r in rows]
            model = None
            for mix,count in ((1,4),(2,3),(4,3)):
                checkpoint = out/f"stage-{mix}.npz"
                if not checkpoint.exists():
                    tmp = out/"training.npz"
                    settings = TrainConfig(mixtures=[mix],iters=[count],n_jobs=1)
                    model = train_acoustic(items,all_phones(),cfg,settings,str(out/"cache"),
                                           str(tmp),reuse_feats=True,initial=model)
                    tmp.replace(checkpoint)
                else:
                    model = AcousticModel.load(checkpoint)
            print("trained",time.perf_counter()-start,flush=True)
            for tag in "CE":
                analyze(tag,model)
            print("elapsed",time.perf_counter()-start,flush=True)


if __name__ == "__main__":
    main()
