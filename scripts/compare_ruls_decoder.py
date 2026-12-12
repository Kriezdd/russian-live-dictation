"""Compare word scoring settings with a fixed external LM on the complete validation set."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from asr.audio import load_audio
from asr.cli import read_manifest
from asr.engines import create_engine, recognize_with_engine
from asr.g2p import normalize_text
from asr.metrics import cer, edit_ops

DATA = Path("data/ruls-pilot")
OUT = DATA / "speaker-comparison/decoder-tuning"
MODEL = "models/ru-gmm-multireader"
LM = "models/voxforge-ru/voxforge_ru.lm.bin"


def evaluate(pair):
    weight, penalty = pair
    entries = read_manifest(str(DATA / "validation.tsv"))
    engine = create_engine("asr", MODEL, dict(lm_scale=weight, word_penalty=penalty), lm_bin=LM)
    refs, hyps = [], []
    s = d = i = n = 0
    name = f"w{weight}_p{penalty}.tsv"
    with (OUT / name).open("w", encoding="utf8") as f:
        for path, text in entries:
            ref = " ".join(normalize_text(text))
            result = recognize_with_engine(engine, load_audio(path, 16000))
            hyp = " ".join(normalize_text(result.text))
            sub, delete, insert = edit_ops(ref.split(), hyp.split())
            s += sub
            d += delete
            i += insert
            n += len(ref.split())
            refs.append(ref)
            hyps.append(hyp)
            print(Path(path).relative_to(DATA.resolve()).as_posix(), ref, hyp, sep="\t", file=f)
    assert len(refs) == 500 and n == 7018
    row = dict(weight=weight, penalty=penalty, cer=cer(refs, hyps), wer=(s+d+i)/n,
               substitutions=s, deletions=d, insertions=i, clips=len(refs), words=n)
    print(row, flush=True)
    return row


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(evaluate, product((6,10,14),(-20,0,15))))
    (OUT / "results.json").write_text(json.dumps(rows,indent=2), encoding="utf8")
