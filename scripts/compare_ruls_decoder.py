"""Compare word scoring settings with a fixed external LM on the complete validation set."""
import argparse
import json
from functools import partial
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


def evaluate(pair, expanded=False, continued=False):
    weight, penalty = pair
    entries = read_manifest(str(DATA / "validation.tsv"))
    model = "models/ru-gmm-20h-16-50000" if expanded else MODEL
    if continued:
        model = "models/ru-gmm-20h-64-continued"
    options = dict(lm_scale=weight, word_penalty=penalty)
    if expanded or continued:
        options["histories"] = 3
    engine = create_engine("asr", model, options, lm_bin=LM)
    refs, hyps = [], []
    s = d = i = n = 0
    name = f"w{weight}_p{penalty}.tsv"
    folder = DATA / "expanded-lexicons/penalties" if expanded else OUT
    if continued:
        folder = DATA / "refinement/decoder-64"
    with (folder / name).open("w", encoding="utf8", buffering=1) as f:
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
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--expanded", action="store_true")
    mode.add_argument("--continued", action="store_true")
    args = parser.parse_args()
    expanded = args.expanded
    folder = DATA / "expanded-lexicons/penalties" if expanded else OUT
    if args.continued:
        folder = DATA / "refinement/decoder-64"
    folder.mkdir(parents=True, exist_ok=True)
    grid = product((6,), (-10, 0, 10)) if expanded else product((6,10,14),(-20,0,15))
    if args.continued:
        grid = product((4, 6, 8), (-20, -10, 0))
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(partial(evaluate, **vars(args)), grid))
    if args.continued:
        baseline = (DATA / "refinement/64-continued.tsv").read_text(encoding="utf8").splitlines()
        for row in rows:
            name = f"w{row['weight']}_p{row['penalty']}.tsv"
            lines = (folder / name).read_text(encoding="utf8").splitlines()
            if any(a.split("\t")[:2] != b.split("\t")[:2] for a, b in zip(lines, baseline, strict=True)):
                raise ValueError(f"Validation mismatch in {name}")
            if name == "w6_p-10.tsv" and lines != baseline:
                raise ValueError("Baseline replay mismatch")
        rows.sort(key=lambda r: (r["wer"], r["cer"], r["insertions"]))
    (folder / "results.json").write_text(json.dumps(rows,indent=2), encoding="utf8")
