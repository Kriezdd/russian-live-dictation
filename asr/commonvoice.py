"""Подготовка Mozilla Common Voice (русский): MP3 -> WAV 16 кГц + манифесты + текст для ЯМ.

Ожидаемая структура после распаковки архива (имена папок могут отличаться):
    <корень>/clips/*.mp3,  train.tsv, dev.tsv, test.tsv, validated.tsv, validated_sentences.tsv
В tsv-файлах нужны колонки `path` и `sentence`. Для конвертации нужен ffmpeg (https://ffmpeg.org).
"""
from __future__ import annotations

import csv
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

from .audio import load_audio, write_wav
from .g2p import normalize_text, tokens_pronounceable

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def find_cv_root(path: str) -> str:
    """Находит папку, в которой лежит `clips/` (ищет вглубь до 4 уровней)."""
    base_depth = path.rstrip(os.sep).count(os.sep)
    for root, dirs, _ in os.walk(path):
        if "clips" in dirs:
            return root
        if root.count(os.sep) - base_depth >= 4:
            dirs[:] = []
    raise FileNotFoundError(f"В {path} не найдена папка clips/. Распакуйте архив: tar -xzf <файл>.tar.gz")


def read_tsv(path: str) -> List[Dict[str, str]]:
    # quoting=NONE: в текстах Common Voice встречаются кавычки, которые нельзя считать CSV-экранированием
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def convert_one(args: Tuple[str, str]) -> bool:
    src, dst = args
    if os.path.exists(dst) and os.path.getsize(dst) > 44:
        return True
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        if src.lower().endswith(".wav"):
            write_wav(dst, load_audio(src, 16000), 16000)
            return True
        r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", src,
                            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", dst],
                           capture_output=True)
        return r.returncode == 0 and os.path.exists(dst)
    except FileNotFoundError:
        raise RuntimeError("Не найден ffmpeg. Установите: Windows — `winget install ffmpeg`, "
                           "macOS — `brew install ffmpeg`, Linux — `sudo apt install ffmpeg`.")


def prepare_common_voice(cv_dir: str, out_dir: str, max_utts: Dict[str, Optional[int]], jobs: int = 4,
                         yo_to_ye: bool = False, seed: int = 0, log=print) -> None:
    root = find_cv_root(cv_dir)
    log(f"Корень Common Voice: {root}")
    os.makedirs(out_dir, exist_ok=True)
    rnd = random.Random(seed)
    held_out_sents = set()                      # предложения dev/test — исключаем из текста для ЯМ
    for split in ("dev", "test"):
        p = os.path.join(root, f"{split}.tsv")
        if os.path.exists(p):
            for row in read_tsv(p):
                held_out_sents.add(" ".join(normalize_text(row.get("sentence", ""), yo_to_ye)))

    for split in ("train", "dev", "test"):
        tsv = os.path.join(root, f"{split}.tsv")
        if not os.path.exists(tsv) or max_utts.get(split, 0) == 0:
            continue
        rows, bad = [], 0
        for row in read_tsv(tsv):
            toks = normalize_text(row.get("sentence", ""), yo_to_ye)
            if toks and tokens_pronounceable(toks) and row.get("path"):
                rows.append((row["path"], " ".join(toks)))
            else:
                bad += 1
        rnd.shuffle(rows)
        lim = max_utts.get(split)
        if lim:
            rows = rows[:lim]
        log(f"[{split}] реплик: {len(rows)} (отброшено из-за цифр/латиницы/пустого текста: {bad}); конвертация MP3 -> WAV ...")
        tasks = [(os.path.join(root, "clips", p),
                  os.path.join(out_dir, "wav", split, os.path.splitext(os.path.basename(p))[0] + ".wav"))
                 for p, _ in rows]
        if jobs > 1:
            with ProcessPoolExecutor(jobs) as ex:
                ok = list(ex.map(convert_one, tasks, chunksize=16))
        else:
            ok = [convert_one(t) for t in tasks]
        n_ok = 0
        with open(os.path.join(out_dir, f"{split}.tsv"), "w", encoding="utf-8") as f:
            for (p, text), (src, dst), good in zip(rows, tasks, ok):
                if good:
                    f.write(f"{os.path.relpath(dst, out_dir)}\t{text}\n")
                    n_ok += 1
        log(f"[{split}] готово: {n_ok} из {len(rows)} -> {os.path.join(out_dir, split + '.tsv')}")

    # текст для языковой модели: все проверенные предложения минус dev/test (иначе тест «подсмотрен» ЯМ)
    src_text = None
    for name in ("validated_sentences.tsv", "validated.tsv"):
        if os.path.exists(os.path.join(root, name)):
            src_text = os.path.join(root, name)
            break
    if src_text:
        seen, n = set(), 0
        with open(os.path.join(out_dir, "lm_text.txt"), "w", encoding="utf-8") as f:
            for row in read_tsv(src_text):
                toks = normalize_text(row.get("sentence", ""), yo_to_ye)
                s = " ".join(toks)
                if toks and tokens_pronounceable(toks) and s not in held_out_sents and s not in seen:
                    seen.add(s)
                    f.write(s + "\n")
                    n += 1
        log(f"[ЯМ] {n} уникальных предложений (без dev/test) -> {os.path.join(out_dir, 'lm_text.txt')}")
    else:
        log("[ЯМ] validated_sentences.tsv не найден — текст для ЯМ не создан")
