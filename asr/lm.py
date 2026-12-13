"""Статистическая N-граммная языковая модель (интерполированное сглаживание Кнесера—Нея).

Чистый Python, без зависимостей. Подходит для корпусов до нескольких миллионов слов.
Для очень больших корпусов обучите модель внешними инструментами (KenLM/SRILM) и добавьте
загрузчик ARPA — интерфейс декодера нужен только метод `logprob(word, history)`.
"""
from __future__ import annotations

import gzip
import json
import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

BOS, EOS = "<s>", "</s>"


class PocketSphinxLM:
    """Оценка слов по внешней модели PocketSphinx в натуральных логарифмах."""

    def __init__(self, path: str):
        try:
            from pocketsphinx import Config, LogMath, NGramModel
        except ImportError as exc:
            raise RuntimeError("Для --lm-bin установите pocketsphinx: pip install pocketsphinx") from exc
        self.logmath = LogMath()
        self.model = NGramModel(Config(), self.logmath, path)

    def logprob(self, word: str, history: Sequence[str] = ()) -> float:
        # Декодер дополняет начало двумя BOS, а внешняя модель использует один.
        context = list(history[-2:])
        if context == [BOS, BOS]:
            context = [BOS]
        score = self.model.prob([word, *reversed(context)])
        return max(self.logmath.log_to_ln(score), math.log(1e-12))


def order_probabilities(lm, word, history):
    return [math.exp(lm.logprob(word, h)) for h in ((), history[-1:], history[-2:])]


class OrderMix:
    """Linear interpolation of unigram, bigram and trigram probabilities."""
    def __init__(self, lm, weights):
        self.lm = lm
        self.weights = tuple(map(float, weights))
        if (len(self.weights) != 3 or min(self.weights) < 0
                or not math.isclose(sum(self.weights), 1.)):
            raise ValueError("Expected normalized order weights")

    @classmethod
    def load(cls, lm, lm_path, config_path):
        import hashlib
        with open(config_path, encoding="utf8") as f:
            config = json.load(f)
        digest = hashlib.sha256()
        with open(lm_path, "rb") as f:
            for block in iter(lambda: f.read(1048576), b""):
                digest.update(block)
        if config["hashes"][1] != digest.hexdigest():
            raise ValueError("Параметры --lm-orders получены для другой языковой модели")
        return cls(lm, config["weights"])

    def logprob(self, word, history=()):
        return math.log(sum(a*b for a, b in zip(self.weights, order_probabilities(self.lm, word, history))))


class NGramLM:
    def __init__(self, order: int = 3, discount: float = 0.75):
        if order < 1:
            raise ValueError("order >= 1")
        self.order = order
        self.discount = discount
        self.counts: List[Dict[Tuple[str, ...], float]] = [dict() for _ in range(order + 1)]  # [k] — k-граммы
        self._ctx_total: List[Dict[Tuple[str, ...], float]] = []
        self._ctx_types: List[Dict[Tuple[str, ...], int]] = []
        self._vocab_size = 1

    # ------------------------------------------------------------------ обучение
    @classmethod
    def train(cls, sentences: Iterable[Sequence[str]], order: int = 3, discount: float = 0.75,
              min_count: int = 1, max_vocab: int = 0) -> "NGramLM":
        lm = cls(order, discount)
        raw: List[Counter] = [Counter() for _ in range(order + 1)]
        for sent in sentences:
            if not sent:
                continue
            seq = [BOS] * (order - 1) + list(sent) + [EOS]
            for i in range(order - 1, len(seq)):
                for k in range(1, order + 1):
                    raw[k][tuple(seq[i - k + 1:i + 1])] += 1
        rare = set()
        if min_count > 1:
            rare |= {g[0] for g, c in raw[1].items() if c < min_count and g[0] != EOS}
        if max_vocab > 0:   # оставляем max_vocab самых частых слов
            words = sorted((c, g[0]) for g, c in raw[1].items() if g[0] != EOS)
            rare |= {w for _, w in words[:-max_vocab]} if len(words) > max_vocab else set()
        if rare:            # n-граммы с редкими словами удаляются
            for k in range(1, order + 1):
                raw[k] = Counter({g: c for g, c in raw[k].items() if not (set(g) & rare)})
        # старший порядок — сырые счётчики; младшие — «счётчики продолжения» (число разных левых контекстов)
        lm.counts[order] = dict(raw[order])
        for k in range(order - 1, 0, -1):
            cont: Counter = Counter()
            for g in raw[k + 1]:
                cont[g[1:]] += 1
            lm.counts[k] = dict(cont)
        lm._finalize()
        return lm

    def _finalize(self) -> None:
        self._ctx_total = [dict() for _ in range(self.order + 1)]
        self._ctx_types = [dict() for _ in range(self.order + 1)]
        for k in range(1, self.order + 1):
            tot: Dict[Tuple[str, ...], float] = defaultdict(float)
            typ: Dict[Tuple[str, ...], int] = defaultdict(int)
            for g, c in self.counts[k].items():
                tot[g[:-1]] += c
                typ[g[:-1]] += 1
            self._ctx_total[k] = dict(tot)
            self._ctx_types[k] = dict(typ)
        self._vocab_size = max(1, len(self.counts[1]))

    # ------------------------------------------------------------------ вероятности
    def vocab(self) -> List[str]:
        return sorted(g[0] for g in self.counts[1] if g[0] != BOS)

    def logprob(self, word: str, history: Sequence[str] = ()) -> float:
        """Натуральный логарифм P(word | history). history — предыдущие слова, ближайшее — последним."""
        h = tuple(history)[-(self.order - 1):] if self.order > 1 else ()
        return math.log(max(self._prob(word, h), 1e-12))

    def _prob(self, w: str, h: Tuple[str, ...]) -> float:
        k = len(h) + 1
        d = self.discount
        tot = self._ctx_total[k].get(h, 0.0)
        if tot <= 0.0:
            return self._prob(w, h[1:]) if h else 1.0 / self._vocab_size
        c = self.counts[k].get(h + (w,), 0.0)
        lower = self._prob(w, h[1:]) if h else 1.0 / self._vocab_size
        types = self._ctx_types[k][h]
        return max(c - d, 0.0) / tot + d * types / tot * lower

    def sentence_logprob(self, words: Sequence[str]) -> float:
        hist = [BOS] * (self.order - 1)
        s = 0.0
        for w in list(words) + [EOS]:
            s += self.logprob(w, hist)
            hist = (hist + [w])[-(self.order - 1):] if self.order > 1 else []
        return s

    def perplexity(self, sentences: Iterable[Sequence[str]]) -> float:
        n, s = 0, 0.0
        for sent in sentences:
            s += self.sentence_logprob(sent)
            n += len(sent) + 1
        return math.exp(-s / max(n, 1))

    # ------------------------------------------------------------------ сохранение
    def save(self, path: str) -> None:
        data = {"order": self.order, "discount": self.discount,
                "counts": {str(k): [[" ".join(g), c] for g, c in self.counts[k].items()]
                           for k in range(1, self.order + 1)}}
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "NGramLM":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        lm = cls(data["order"], data["discount"])
        for k in range(1, lm.order + 1):
            lm.counts[k] = {tuple(s.split(" ")): c for s, c in data["counts"][str(k)]}
        lm._finalize()
        return lm
