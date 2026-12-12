"""Train nested RuLS subsets and compare checkpoints with fixed decoder settings."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from scripts.prepare_ruls_speakers import main as prepare
from scripts.prepare_ruls_pilot import ROOT
from asr.metrics import edit_ops


def run(args, log):
    with log.open("w", encoding="utf8") as output:
        subprocess.run([sys.executable, "-X", "utf8", "-m", "asr", *map(str, args)],
                       check=True, stdout=output, stderr=subprocess.STDOUT)


def summarize(hours, mixtures):
    folder = ROOT / f"{hours}h"
    baseline = ROOT / "speaker-comparison/histories-3.tsv"
    reference = [line.split("\t")[:2] for line in baseline.read_text(encoding="utf8").splitlines()]
    assert len(reference) == 500
    results = []
    for mix in mixtures:
        path = folder / f"validation-{mix}.tsv"
        lines = path.read_text(encoding="utf8").splitlines()
        substitutions = deletions = insertions = words = chars = errors = 0
        normalized = []
        for line, (expected, transcript) in zip(lines, reference, strict=True):
            audio, ref, hyp = line.split("\t")
            assert Path(audio).name == Path(expected).name and transcript == ref
            normalized.append(f"{expected}\t{ref}\t{hyp}\n")
            s, d, i = edit_ops(ref.split(), hyp.split())
            substitutions += s
            deletions += d
            insertions += i
            words += len(ref.split())
            chars += len(ref)
            errors += sum(edit_ops(ref, hyp))
        path.write_text("".join(normalized), encoding="utf8")
        row = dict(mixtures=mix, cer=errors/chars, wer=(substitutions+deletions+insertions)/words,
                   substitutions=substitutions, deletions=deletions, insertions=insertions)
        print(row, flush=True)
        results.append(row)
    (folder / "results.json").write_text(json.dumps(results, indent=2), encoding="utf8")


def main(hours):
    folder = ROOT / f"{hours}h"
    prepare(float("inf") if hours == 93 else hours * 3600, folder)
    training = folder / "training"
    stages = [1, 2, 4, 8, 16]
    evaluated = stages[-3:] if hours == 20 else stages[-2:]
    run(["train", "--manifest", folder / "train.tsv", "--out", training, "--jobs", 6,
         "--mixtures", ",".join(map(str, stages)), "--iters", "4" + ",3"*(len(stages)-1)],
        folder / "training.log")
    for mix in evaluated:
        model = Path(f"models/ru-gmm-{hours}h-{mix}")
        model.mkdir(exist_ok=True)
        for name in ("config.json", "lexicon.txt"):
            shutil.copyfile(Path("models/ru-gmm-tuned") / name, model / name)
        checkpoint = training / "work" / f"acoustic-{mix}.npz"
        if mix == stages[-1]:
            checkpoint = training / "acoustic.npz"
        shutil.copyfile(checkpoint, model / "acoustic.npz")
        run(["evaluate", "--model", model, "--lm-bin", "models/voxforge-ru/voxforge_ru.lm.bin",
             "--histories", 3, "--manifest", ROOT / "validation.tsv", "--show", 0,
             "--out", folder / f"validation-{mix}.tsv"], folder / f"validation-{mix}.log")
    summarize(hours, evaluated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("hours", type=int, choices=(20, 50, 93), help="93 selects all unique training clips")
    main(parser.parse_args().hours)
