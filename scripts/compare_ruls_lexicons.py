"""Run from the repository root: python -m scripts.compare_ruls_lexicons."""
import heapq
import json
import os
import re
import shutil
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from asr.audio import load_audio
from asr.cli import read_manifest
from asr.engines import create_engine, recognize_with_engine
from asr.g2p import Lexicon, g2p_word, normalize_text
from asr.metrics import cer, wer

BASE = Path("models/ru-gmm")
LM = Path("models/voxforge-ru/voxforge_ru.lm.bin")
DATA = Path("data/ruls-pilot")
OUT = DATA / "lexicon-comparison"


def ranked_words():
    with LM.with_suffix("").with_suffix(".arpa").open(encoding="utf8") as source:
        for line in source:
            if line.strip() == "\\1-grams:":
                break
        for line in source:
            if not line.strip():
                break
            score, word, *_ = line.split()
            if re.fullmatch("[а-яё]+", word):
                yield float(score), word


def prepare():
    lex = Lexicon.load(BASE / "lexicon.txt")
    models = [BASE]
    candidates = iter(heapq.nlargest(12000, ranked_words()))
    for size in (8000, 12000):
        while len(lex) < size:
            _, word = next(candidates)
            if word not in lex:
                phones = g2p_word(word)
                if phones:
                    lex.add(word, phones)
        folder = Path(f"models/ru-gmm-{size}")
        folder.mkdir(exist_ok=True)
        for name in ("acoustic.npz", "config.json"):
            shutil.copyfile(BASE / name, folder / name)
        lex.save(folder / "lexicon.txt")
        models.append(folder)
    return models


def main():
    models = prepare()
    entries = read_manifest(str(DATA / "validation.tsv"))
    OUT.mkdir(exist_ok=True)
    results = []
    for model in models:
        engine = create_engine("asr", str(model), lm_bin=str(LM))
        lex = engine.model.lexicon
        refs, hyps = [], []
        oov = tokens = 0
        audio = seconds = 0.0
        with (OUT / f"{len(lex)}.tsv").open("w", encoding="utf8") as output:
            for path, text in entries:
                words = normalize_text(text)
                tokens += len(words)
                oov += sum(w not in lex for w in words)
                result = recognize_with_engine(engine, load_audio(path, engine.sample_rate))
                audio += result.audio_sec
                seconds += result.proc_sec
                refs.append(" ".join(words))
                hyps.append(" ".join(normalize_text(result.text)))
                print(Path(path).relative_to(DATA.resolve()).as_posix(), refs[-1], hyps[-1],
                      sep="\t", file=output)
        row = dict(words=len(lex), clips=len(refs), audio_sec=audio, processing_sec=seconds,
                   cer=cer(refs, hyps), wer=wer(refs, hyps), rtf=seconds/audio,
                   oov_tokens=oov, tokens=tokens, oov=oov/tokens)
        results.append(row)
        print(row, flush=True)
        (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
