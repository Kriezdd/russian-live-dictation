"""Matched order interpolation experiment. Keep per-utterance data local."""
import argparse
import hashlib
import json
from pathlib import Path
import time


from asr.audio import load_audio
from asr.engines import recognize_with_engine
from asr.lm import NGramLM, OrderMix
from asr.model import ASRModel
from scripts.compare_lm_dev import Interpolation
from scripts.generalization import LM, MIC, MODEL, ROOT, read, select

OUT = ROOT.parent/"local-audit/order-mix-v2"
TRAIN = ROOT/"20h/train.json"
CONFIG = Path("configs/voxforge-orders.json")


def engines():
    model = ASRModel.load(MODEL, LM)
    vox = model.lm
    control = model.recognizer()  # Each decoder retains the LM it was created with.
    model.lm = OrderMix.load(vox, LM, CONFIG)
    orders = model.recognizer()
    model.lm = Interpolation(vox, NGramLM.train(r["text"].split() for r in read(TRAIN)))
    half = model.recognizer()
    return dict(base=control, orders=orders, half=half)


def inputs(tag):
    if tag == "E":
        from scripts.fleurs_dev import inputs as external
        yield from external()
        return
    if tag == "D":
        for row in read(MIC/"results.json")["recordings"]:
            signal = load_audio(str(MIC.parent/row["wav"]))
            for p in row["phrases"]:
                yield "mic", p["ref"], signal[p["start"]:p["end"]]
    else:
        for _, reader, path, ref in select(18, tag):
            yield reader, ref, load_audio(str(path))


def fingerprint_inputs():
    # Do not mix checkpoints if the experiment or model changes.
    files = [CONFIG, TRAIN, MODEL/"config.json", MODEL/"lexicon.txt", MODEL/"acoustic.npz",
             Path("asr/decoder.py"), Path("asr/lm.py"), Path("scripts/compare_lm_dev.py")]
    fingerprint = hashlib.sha256()
    for source in files:
        data = source.read_bytes()
        if source.suffix != ".npz":
            data = data.replace(b"\r\n", b"\n")
        fingerprint.update(hashlib.sha256(data).digest())
    return fingerprint.hexdigest()


def evaluate(tag, split):
    start = time.perf_counter()
    systems = engines()
    version = fingerprint_inputs()
    folder = OUT/tag
    folder.mkdir(parents=True, exist_ok=True)
    for i, (reader, ref, x) in enumerate(inputs(tag)):
        if split != "all" and (split == "second") != (i >= 27):
            continue
        path = folder/f"{i:03}.json"
        digest = hashlib.sha256(x.tobytes()).hexdigest()
        if path.exists():
            prior = read(path)
            if (prior.get("version"), prior["digest"], prior["ref"], prior["reader"]) != (
                    version, digest, ref, reader):
                raise ValueError(f"Incompatible checkpoint: {path}")
            continue
        obj = dict(version=version, digest=digest, reader=reader, ref=ref, seconds=len(x)/16000)
        names = list(systems)
        for name in names[i%3:]+names[:i%3]:
            result = recognize_with_engine(systems[name], x)
            obj[name] = result.text
            obj[name+"_sec"] = result.proc_sec
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")
        temp.replace(path)
        print(tag, i, round(time.perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=list("BCDE"))
    parser.add_argument("--split", choices=["first","second","all"], default="all")
    args = parser.parse_args()
    if args.tag in "DE" and args.split != "all":
        parser.error("Use the full diagnostic slice")
    evaluate(args.tag, args.split)
