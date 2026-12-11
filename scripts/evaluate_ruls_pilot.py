"""Select the external LM weight on validation, then evaluate on unseen readers."""
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

DATA = Path("data/ruls-pilot")
MODEL = Path("models/ru-gmm")
LM = "models/voxforge-ru/voxforge_ru.lm.bin"


def evaluate(split, name, *extra):
    command = [sys.executable, "-X", "utf8", "-m", "asr", "evaluate",
               "--manifest", str(DATA / f"{split}.tsv"), "--model", str(MODEL),
               "--out", str(DATA / f"{name}.tsv"), "--show", "0", *extra]
    result = subprocess.run(command, check=True, capture_output=True, encoding="utf8",
                            env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
    print(name, result.stdout.strip(), flush=True)
    (DATA / f"{name}.log").write_text(result.stdout + result.stderr, encoding="utf8")
    match = re.search(r"CER = ([\d.]+)%\s+WER = ([\d.]+)%\s+RTF = ([\d.]+)", result.stdout)
    return dict(zip(("cer_percent", "wer_percent", "rtf"), map(float, match.groups())))


def main():
    lines = (DATA / "validation.tsv").read_text(encoding="utf8").splitlines()
    sample = random.Random(37).sample(lines, 60)
    (DATA / "validation-tuning.tsv").write_text("\n".join(sample)+"\n", encoding="utf8")
    candidates = {}
    for weight in (3, 7, 10):
        candidates[weight] = evaluate("validation-tuning", f"validation-lm{weight}",
                                      "--lm-bin", LM, "--lm-scale", str(weight))
    weight = min(candidates, key=lambda w: candidates[w]["cer_percent"])
    config = MODEL / "config.json"
    values = json.loads(config.read_text(encoding="utf8"))
    values["decoder"]["lm_scale"] = weight
    config.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf8")
    results = dict(validation=candidates, selected_weight=weight)
    results["test_external"] = evaluate("test", "test-external", "--lm-bin", LM)
    results["test_native_same_weight"] = evaluate("test", "test-native")
    (DATA / "results.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
