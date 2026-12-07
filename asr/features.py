"""Потоковое извлечение признаков: 13 MFCC + Delta + Delta-Delta (39-мерный вектор на кадр).

Один и тот же код используется и при обучении (весь файл целиком), и при распознавании
с микрофона (блоками). Результат не зависит от размера блоков — это проверяется в tests/.

Конвейер:  кадры 25 мс / шаг 10 мс -> пред-акцент -> Хэмминг -> |FFT|^2 -> мел-банк (26)
           -> log -> DCT (13) -> лифтер -> каузальная скользящая CMN -> Delta, Delta-Delta.
Delta/Delta-Delta используют +-2 кадра, поэтому признаки появляются с задержкой 4 кадра (40 мс).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .config import FeatureConfig

# порог ~ уровень шума квантования 16 бит: цифровой ноль не уводит признаки далеко от обычной тишины
_LOG_FLOOR = 1e-8


def _mel_filterbank(sr: int, n_fft: int, n_mels: int, low: float, high: float) -> np.ndarray:
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mel_pts = np.linspace(hz2mel(low), hz2mel(high), n_mels + 2)
    hz_pts = mel2hz(mel_pts)
    bins = np.arange(n_fft // 2 + 1) * sr / n_fft
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(n_mels):
        l, c, r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (bins - l) / (c - l)
        down = (r - bins) / (r - c)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


class FeatureExtractor:
    """Потоковый извлекатель признаков. Использование:

        fe = FeatureExtractor(cfg, cmn_prior)
        feats = fe.accept(chunk)      # сколько кадров готово — столько и вернётся (может быть 0)
        feats = fe.flush()            # в конце высказывания: дописать «хвост» (последние 4 кадра)
        fe.reset()                    # новое высказывание
    """

    def __init__(self, cfg: FeatureConfig, cmn_prior: Optional[np.ndarray] = None):
        self.cfg = cfg
        sr = cfg.sample_rate
        self.frame_len = int(round(sr * cfg.frame_length_ms / 1000.0))
        self.shift = int(round(sr * cfg.frame_shift_ms / 1000.0))
        C = cfg.n_ceps
        self._win = np.hamming(self.frame_len).astype(np.float32)
        self._fb = _mel_filterbank(sr, cfg.n_fft, cfg.n_mels, cfg.low_freq, cfg.high_freq).astype(np.float32)
        n = np.arange(cfg.n_mels)
        k = np.arange(C)[:, None]
        self._dct = (np.sqrt(2.0 / cfg.n_mels) * np.cos(np.pi * k * (n + 0.5) / cfg.n_mels)).astype(np.float32)
        if cfg.lifter > 0:
            self._lift = (1.0 + 0.5 * cfg.lifter * np.sin(np.pi * np.arange(C) / cfg.lifter)).astype(np.float32)
        else:
            self._lift = np.ones(C, np.float32)
        self.cmn_prior = np.zeros(C) if cmn_prior is None else np.asarray(cmn_prior, dtype=np.float64)
        self.reset()

    # ------------------------------------------------------------------ состояние
    def reset(self) -> None:
        C = self.cfg.n_ceps
        self._rest = np.zeros(0, np.float32)       # неиспользованные отсчёты
        self._raw_hist = np.zeros((0, C))          # последние (W-1) «сырых» статических кадров для CMN
        self._S = np.zeros((0, C))                 # CMN-нормированные статические кадры (буфер)
        self._base = 0                             # глобальный индекс кадра self._S[0]
        self._next = 0                             # индекс следующего кадра на выдачу
        self._total = 0                            # всего статических кадров получено
        self._flushed = False

    # ------------------------------------------------------------------ статические MFCC
    def _static(self, frames: np.ndarray) -> np.ndarray:
        """frames: (n, frame_len) float32 -> (n, n_ceps) float64 (без CMN)."""
        cfg = self.cfg
        f = frames - frames.mean(axis=1, keepdims=True)
        g = np.empty_like(f)
        g[:, 0] = f[:, 0] * (1.0 - cfg.preemphasis)
        g[:, 1:] = f[:, 1:] - cfg.preemphasis * f[:, :-1]
        g *= self._win
        spec = np.abs(np.fft.rfft(g, cfg.n_fft, axis=1)) ** 2
        mel = spec @ self._fb.T
        logmel = np.log(np.maximum(mel, _LOG_FLOOR))
        return ((logmel @ self._dct.T) * self._lift).astype(np.float64)

    def static_frames(self, samples: np.ndarray) -> np.ndarray:
        """Статические MFCC всего сигнала без CMN и без состояния (для оценки среднего по корпусу)."""
        x = np.asarray(samples, dtype=np.float32)
        L, H = self.frame_len, self.shift
        if len(x) < L:
            return np.zeros((0, self.cfg.n_ceps))
        n = 1 + (len(x) - L) // H
        win = np.lib.stride_tricks.sliding_window_view(x, L)[::H][:n]
        return np.concatenate([self._static(win[i:i + 2048]) for i in range(0, n, 2048)])

    # ------------------------------------------------------------------ CMN
    def _cmn(self, raw: np.ndarray) -> np.ndarray:
        W, pw = self.cfg.cmn_window, self.cfg.cmn_prior_weight
        if W <= 0:
            return raw
        C = self.cfg.n_ceps
        h = len(self._raw_hist)
        allr = np.concatenate([self._raw_hist, raw])
        cs = np.vstack([np.zeros((1, C)), np.cumsum(allr, axis=0)])
        k = np.arange(h, h + len(raw))
        start = np.maximum(0, k - W + 1)
        sums = cs[k + 1] - cs[start]
        cnt = (k + 1 - start)[:, None]
        mean = (sums + pw * self.cmn_prior) / (cnt + pw)
        self._raw_hist = allr[-(W - 1):] if W > 1 else allr[:0]
        return raw - mean

    # ------------------------------------------------------------------ потоковый интерфейс
    def accept(self, samples: np.ndarray) -> np.ndarray:
        """Принимает float32-отсчёты, возвращает (n_new, 39) новых готовых кадров."""
        x = np.concatenate([self._rest, np.asarray(samples, dtype=np.float32)])
        L, H = self.frame_len, self.shift
        if len(x) < L:
            self._rest = x
            return self._empty()
        n = 1 + (len(x) - L) // H
        win = np.lib.stride_tricks.sliding_window_view(x, L)[::H][:n]
        raw = np.concatenate([self._static(win[i:i + 2048]) for i in range(0, n, 2048)])
        self._rest = x[n * H:].copy()
        return self._push(self._cmn(raw), flush=False)

    def flush(self) -> np.ndarray:
        """Завершить высказывание: выдать оставшиеся кадры (хвост дополняется повтором последнего)."""
        return self._push(np.zeros((0, self.cfg.n_ceps)), flush=True)

    def extract(self, samples: np.ndarray) -> np.ndarray:
        """Признаки всего сигнала сразу (для обучения). Сбрасывает состояние."""
        self.reset()
        a = self.accept(samples)
        b = self.flush()
        return np.concatenate([a, b]) if len(b) else a

    def _empty(self) -> np.ndarray:
        return np.zeros((0, self.cfg.feat_dim), np.float32)

    def _push(self, S: np.ndarray, flush: bool) -> np.ndarray:
        if len(S) and self._total == 0:                      # левое «зеркальное» дополнение для Delta
            self._S = np.repeat(S[:1], 4, axis=0)
            self._base = -4
        if len(S):
            self._S = np.concatenate([self._S, S])
            self._total += len(S)
        if flush and self._total > 0 and not self._flushed:
            self._S = np.concatenate([self._S, np.repeat(self._S[-1:], 4, axis=0)])
            self._flushed = True
        if self._total == 0:
            return self._empty()
        last_emit = self._base + len(self._S) - 1 - 4
        if last_emit < self._next:
            return self._empty()
        A = self._S
        a, b = self._next - self._base, last_emit - self._base
        rr = np.arange(a - 2, b + 3)
        D = (A[rr + 1] - A[rr - 1] + 2.0 * (A[rr + 2] - A[rr - 2])) / 10.0
        j = np.arange(2, 2 + (b - a + 1))
        DD = (D[j + 1] - D[j - 1] + 2.0 * (D[j + 2] - D[j - 2])) / 10.0
        out = np.hstack([A[a:b + 1], D[2:2 + (b - a + 1)], DD]).astype(np.float32)
        self._next = last_emit + 1
        keep_from = self._next - 4 - self._base
        if keep_from > 0:
            self._S = self._S[keep_from:]
            self._base += keep_from
        return out
