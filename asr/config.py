"""Конфигурация проекта. Все настройки — dataclass'ы, сохраняются в model/config.json."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from typing import List, Optional


@dataclass
class FeatureConfig:
    """Акустические признаки: 13 MFCC + Delta + Delta-Delta = 39 измерений (п. 5 требований)."""
    sample_rate: int = 16000
    frame_length_ms: float = 25.0
    frame_shift_ms: float = 10.0
    preemphasis: float = 0.97
    n_fft: int = 512
    n_mels: int = 26
    n_ceps: int = 13                 # c0..c12
    low_freq: float = 20.0
    high_freq: float = 7600.0
    lifter: float = 22.0
    # Скользящая (каузальная) CMN: одинаково работает и при обучении, и в потоке.
    cmn_window: int = 300            # кадров (~3 с); 0 = выключить
    cmn_prior_weight: float = 100.0  # «вес» глобального среднего на старте потока (в кадрах)

    @property
    def feat_dim(self) -> int:
        return self.n_ceps * 3


@dataclass
class TrainConfig:
    """Обучение монофонной GMM-HMM (Viterbi-обучение с мягким назначением компонент)."""
    mixtures: Optional[List[int]] = None   # расписание числа гауссиан на состояние
    iters: Optional[List[int]] = None      # итераций на каждом этапе
    var_floor_ratio: float = 0.02          # нижняя граница дисперсии = ratio * глобальная дисперсия
    min_comp_occ: float = 5.0              # минимум кадров на компоненту, иначе параметры не обновляются
    sil_prob: float = 0.3                  # вероятность паузы между словами при выравнивании
    min_utt_sec: float = 0.3
    max_utt_sec: float = 30.0
    n_jobs: int = 1
    prior_utts: int = 300                  # сколько реплик использовать для оценки среднего (CMN prior)
    seed: int = 0

    def __post_init__(self):
        if self.mixtures is None:
            self.mixtures = [1, 2, 4, 8, 16]
        if self.iters is None:
            self.iters = [6, 4, 4, 4, 6]
        if len(self.iters) != len(self.mixtures):
            raise ValueError("iters и mixtures должны быть одной длины")


@dataclass
class DecoderConfig:
    """Параметры потокового декодера (подбираются командой `tune`)."""
    beam: float = 250.0           # отсечение по лучу (лог-правдоподобие)
    lm_scale: float = 10.0        # вес языковой модели
    word_penalty: float = 0.0     # штраф (<0) / бонус (>0) за каждое слово
    sil_prob: float = 0.3         # вероятность паузы после слова
    max_word_ends: int = 40       # сколько гипотез конца слова рассматривать за кадр
    histories: int = 1           # число контекстов на границе слова


def to_dict(cfg) -> dict:
    return asdict(cfg)


def from_dict(cls, d: dict):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in (d or {}).items() if k in names})


def save_json(path, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
