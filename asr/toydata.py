"""Синтетический «игрушечный» корпус для проверки всего конвейера БЕЗ реальных записей.

Каждой фонеме сопоставляется свой искусственный звук (набор формант / полос шума), слова озвучиваются
по правилам G2P, добавляются паузы и шум. Это НЕ речь: данные нужны только для того, чтобы быстро
убедиться, что обучение -> декодирование -> метрики работают и что CER уходит в ноль.
Для реального качества нужны настоящие записи (см. README, раздел «Данные»).
"""
from __future__ import annotations

import os
import random
from typing import List, Tuple

import numpy as np

from .audio import write_wav
from .g2p import g2p_word, phone_inventory

SR = 16000

_VERBS = {"включи": ["свет", "музыку", "радио", "телевизор"],
          "выключи": ["свет", "музыку", "радио", "телевизор"],
          "открой": ["окно", "дверь"],
          "закрой": ["окно", "дверь"]}
_PLACES = [("на", "кухне"), ("в", "комнате"), ("в", "спальне"), ("в", "ванной")]
_TAILS = [None, "пожалуйста", "сейчас"]

_VOWEL_FORMANTS = {"a": (700, 1200), "o": (500, 900), "u": (350, 800), "e": (550, 1800),
                   "i": (300, 2200), "y": (350, 1600)}


def random_sentence(rnd: random.Random) -> List[str]:
    verb = rnd.choice(list(_VERBS))
    words = [verb, rnd.choice(_VERBS[verb])]
    if rnd.random() < 0.7:
        words += list(rnd.choice(_PLACES))
    tail = rnd.choice(_TAILS)
    if tail:
        words.append(tail)
    return words


def _phone_spec(phone: str):
    """Детерминированные параметры «звука» фонемы."""
    idx = phone_inventory().index(phone)
    r = np.random.RandomState(1000 + idx * 7)
    base = phone[:-1] if phone.endswith("j") and len(phone) > 1 and phone not in ("j",) else phone
    if base in _VOWEL_FORMANTS:
        f1, f2 = _VOWEL_FORMANTS[base]
        return dict(voiced=True, centers=[(f1, 120), (f2, 180), (2700, 250)], dur=0.11, level=0.10)
    voiced = r.rand() < 0.45
    if voiced:
        f1, f2 = r.uniform(250, 900), r.uniform(1000, 2900)
        if phone.endswith("j") and phone != "j":
            f2 += 400
        return dict(voiced=True, centers=[(f1, 150), (f2, 250), (r.uniform(3000, 4500), 300)],
                    dur=0.08, level=0.05)
    c = r.uniform(1200, 6500)
    return dict(voiced=False, centers=[(c, r.uniform(300, 1200)), (min(c * 0.6 + 400, 7000), 400)],
                dur=0.09, level=0.035)


def _synth_phone(phone: str, rng: np.random.RandomState, f0: float, fscale: float, speed: float) -> np.ndarray:
    sp = _phone_spec(phone)
    n = max(int(sp["dur"] * speed * rng.uniform(0.85, 1.2) * SR), 400)
    if sp["voiced"]:
        src = np.zeros(n)
        pos, period = 0.0, SR / f0
        while pos < n:
            src[int(pos)] = 1.0
            pos += period * rng.uniform(0.98, 1.02)
        src += 0.03 * rng.randn(n)
    else:
        src = rng.randn(n)
    spec = np.fft.rfft(src)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    env = np.full_like(f, 0.003)
    for c, bw in sp["centers"]:
        env += np.exp(-0.5 * ((f - c * fscale) / bw) ** 2)
    y = np.fft.irfft(spec * env, n)
    y *= sp["level"] / (np.sqrt(np.mean(y * y)) + 1e-9)
    ramp = int(0.01 * SR)
    win = np.ones(n)
    win[:ramp] = np.linspace(0, 1, ramp)
    win[-ramp:] = np.linspace(1, 0, ramp)
    return y * win


def synth_utterance(words: List[str], rng: np.random.RandomState) -> np.ndarray:
    f0, fscale, speed = rng.uniform(95, 145), rng.uniform(0.93, 1.07), rng.uniform(0.85, 1.15)
    parts = [np.zeros(int(rng.uniform(0.3, 0.6) * SR))]
    for wi, w in enumerate(words):
        if wi > 0:
            parts.append(np.zeros(int(rng.uniform(0.04, 0.12) * SR)))
        for ph in g2p_word(w):
            parts.append(_synth_phone(ph, rng, f0, fscale, speed))
    parts.append(np.zeros(int(rng.uniform(0.3, 0.6) * SR)))
    y = np.concatenate(parts)
    snr = rng.uniform(22, 32)
    sig_rms = np.sqrt(np.mean(y[y != 0] ** 2)) if np.any(y != 0) else 0.05
    y = y + rng.randn(len(y)) * sig_rms * 10 ** (-snr / 20)
    return (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32)


def make_toy_corpus(out_dir: str, n_train: int = 200, n_dev: int = 30, n_lm_sentences: int = 2000,
                    seed: int = 0) -> Tuple[str, str, str]:
    """Создаёт wav-файлы, train.tsv, dev.tsv и lm_corpus.txt. Возвращает пути к трём файлам."""
    os.makedirs(os.path.join(out_dir, "wav"), exist_ok=True)
    rnd = random.Random(seed)
    rng = np.random.RandomState(seed)
    paths = {}
    for split, n in (("train", n_train), ("dev", n_dev)):
        lines = []
        for i in range(n):
            words = random_sentence(rnd)
            rel = f"wav/{split}_{i:05d}.wav"
            write_wav(os.path.join(out_dir, rel), synth_utterance(words, rng), SR)
            lines.append(f"{rel}\t{' '.join(words)}")
        p = os.path.join(out_dir, f"{split}.tsv")
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        paths[split] = p
    lm_path = os.path.join(out_dir, "lm_corpus.txt")
    with open(lm_path, "w", encoding="utf-8") as f:
        for _ in range(n_lm_sentences):
            f.write(" ".join(random_sentence(rnd)) + "\n")
    return paths["train"], paths["dev"], lm_path
