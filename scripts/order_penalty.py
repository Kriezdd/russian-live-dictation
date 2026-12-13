"""Fixed -14 vs -10 word penalty. Reuse only matched order-mix controls."""
import argparse
import hashlib
import json
import time

from asr.engines import create_engine, recognize_with_engine
from scripts.order_mix import OUT, CONFIG, MODEL, LM, inputs, read, fingerprint_inputs
from scripts.order_report import metrics
from asr.g2p import Lexicon


def evaluate(tag):
    start = time.perf_counter()
    engine = create_engine("asr", MODEL, {"word_penalty": -14}, lm_bin=LM, lm_orders=CONFIG)
    assert engine.model.decoder_cfg.word_penalty == -10
    version = fingerprint_inputs()
    folder = OUT/"penalty14"/tag
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (reader, ref, x) in enumerate(inputs(tag)):
        path = folder/f"{i:03}.json"
        control = read(OUT/tag/path.name)
        digest = hashlib.sha256(x.tobytes()).hexdigest()
        if (control["version"],control["reader"],control["ref"],control["digest"]) != (
                version, reader, ref, digest):
            raise ValueError(path)
        if not path.exists():
            result = recognize_with_engine(engine, x)
            row = dict(reader=reader, ref=ref, digest=digest, version=version,
                       seconds=result.audio_sec, base=control["orders"], base_sec=control["orders_sec"],
                       penalty14=result.text, penalty14_sec=result.proc_sec)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(row, ensure_ascii=False),encoding="utf8")
            temp.replace(path)
        row = read(path)
        if row["digest"] != digest or row["version"] != version or row["base"] != control["orders"]:
            raise ValueError(path)
        rows.append(row)
        if i%10 == 0:
            print(tag, i, time.perf_counter()-start, flush=True)
    if len(rows) != {"C":54, "E":14}[tag]:
        raise ValueError("Incomplete inputs")
    groups = {"all":rows}
    if tag == "C":
        groups.update(first=rows[:27], second=rows[27:])
    lex = Lexicon.load(MODEL/"lexicon.txt")
    report = {k:metrics(v, lex, ("base","penalty14")) for k,v in groups.items()}
    (folder.parent/f"{tag}.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report, time.perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=["C","E"])
    evaluate(parser.parse_args().tag)
