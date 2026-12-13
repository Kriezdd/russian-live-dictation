"""Continue training the 20h checkpoint on the same speech and feature cache."""
import os
import shutil
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from asr.acoustic import AcousticModel
from asr.cli import read_manifest
from asr.config import TrainConfig
from asr.g2p import Lexicon, all_phones, normalize_text
from asr.train import train_acoustic

DATA = Path("data/ruls-pilot/20h")
BASE = Path("models/ru-gmm-20h-16-50000")
OUT = Path("models/ru-gmm-20h-32-50000")


def main(base=BASE, out=OUT, mix=32):
    entries = read_manifest(str(DATA / "train.tsv"))
    lex, bad = Lexicon.build(w for _, text in entries for w in normalize_text(text))
    if bad or len(entries) != 11909:
        raise ValueError("Unexpected training manifest")
    items = [(p, [lex.prons[w][0] for w in normalize_text(text)]) for p, text in entries]
    model = AcousticModel.load(base / "acoustic.npz")
    out.mkdir(exist_ok=True)
    cfg = TrainConfig(mixtures=[mix], iters=[5], n_jobs=6)
    train_acoustic(items, all_phones(), model.feat_cfg, cfg, str(DATA / "training/work"),
                   str(out / "acoustic.npz"), reuse_feats=True, initial=model)
    for name in ("config.json", "lexicon.txt"):
        shutil.copyfile(base / name, out / name)


if __name__ == "__main__":
    main()
