"""Акустическая модель GMM-HMM: фонемы = 3 эмитирующих состояния слева направо,
в каждом состоянии — смесь диагональных гауссиан. Тишина `sil` устроена так же.

Ключевая развязка архитектуры (п. 4 требований: «архитектура не должна ограничивать развитие»):
декодер зависит только от интерфейса `AcousticScorer.log_likelihoods(frames) -> (n, n_pstates)`.
Чтобы подключить нейросеть (DNN-HMM / гибрид), достаточно реализовать этот метод
(лог-апостериоры, поделённые на априорные вероятности состояний) — словарь, ЯМ и декодер не меняются.
"""
from __future__ import annotations

import json
from typing import List, Optional, Protocol

import numpy as np

from .config import FeatureConfig, from_dict, to_dict

LOG2PI = float(np.log(2.0 * np.pi))
STATES_PER_PHONE = 3


def logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def comp_loglik(X: np.ndarray, weights: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
    """log(w_m * N(x | mu_m, diag(var_m))) для всех состояний и компонент.

    X: (T, D);  weights: (S, M);  means, vars_: (S, M, D)  ->  (T, S, M)
    """
    S, M, D = means.shape
    inv = 1.0 / vars_
    const = np.log(np.maximum(weights, 1e-10)) - 0.5 * (D * LOG2PI + np.log(vars_).sum(-1) + (means ** 2 * inv).sum(-1))
    A = (-0.5 * inv).reshape(S * M, D)
    B = (means * inv).reshape(S * M, D)
    ll = (X * X) @ A.T + X @ B.T + const.reshape(-1)
    return ll.reshape(X.shape[0], S, M)


class AcousticScorer(Protocol):
    """Интерфейс, который нужен декодеру."""
    n_pstates: int

    def log_likelihoods(self, feats: np.ndarray) -> np.ndarray:
        """(n, feat_dim) -> (n, n_pstates): log p(x_t | состояние)."""
        ...


class AcousticModel:
    """Параметры GMM-HMM. Состояние с номером p*3+k — k-е состояние фонемы p."""

    def __init__(self, phones: List[str], feat_cfg: FeatureConfig, n_mix: int = 1,
                 cmn_prior: Optional[np.ndarray] = None):
        self.phones = list(phones)
        self.feat_cfg = feat_cfg
        S, D = len(phones) * STATES_PER_PHONE, feat_cfg.feat_dim
        self.weights = np.full((S, n_mix), 1.0 / n_mix)
        self.means = np.zeros((S, n_mix, D))
        self.vars = np.ones((S, n_mix, D))
        self.trans_self = np.full(S, 0.6)        # вероятность петли; переход вперёд = 1 - петля
        self.cmn_prior = np.zeros(feat_cfg.n_ceps) if cmn_prior is None else np.asarray(cmn_prior, float)

    @property
    def n_pstates(self) -> int:
        return len(self.phones) * STATES_PER_PHONE

    @property
    def n_mix(self) -> int:
        return self.weights.shape[1]

    @property
    def sil_id(self) -> int:
        return self.phones.index("sil")

    @property
    def phone_to_id(self):
        return {p: i for i, p in enumerate(self.phones)}

    def init_flat(self, mean: np.ndarray, var: np.ndarray) -> None:
        """Плоский старт: все состояния — одна гауссиана с глобальным средним/дисперсией."""
        self.weights = np.ones((self.n_pstates, 1))
        self.means = np.tile(mean, (self.n_pstates, 1, 1))
        self.vars = np.tile(var, (self.n_pstates, 1, 1))

    def split_mixtures(self, shift: float = 0.2) -> None:
        """Удвоить число компонент: каждая гауссиана -> две, средние сдвигаются на +-shift*sigma."""
        sd = np.sqrt(self.vars)
        self.means = np.concatenate([self.means - shift * sd, self.means + shift * sd], axis=1)
        self.vars = np.concatenate([self.vars, self.vars], axis=1)
        self.weights = np.concatenate([self.weights, self.weights], axis=1) / 2.0

    # ------------------------------------------------------------------ сохранение
    def save(self, path: str) -> None:
        np.savez_compressed(
            path, phones=np.array(self.phones), weights=self.weights, means=self.means, vars=self.vars,
            trans_self=self.trans_self, cmn_prior=self.cmn_prior,
            feat_cfg=np.array(json.dumps(to_dict(self.feat_cfg))))

    @classmethod
    def load(cls, path: str) -> "AcousticModel":
        z = np.load(path, allow_pickle=False)
        cfg = from_dict(FeatureConfig, json.loads(str(z["feat_cfg"])))
        m = cls([str(p) for p in z["phones"]], cfg, cmn_prior=z["cmn_prior"])
        m.weights, m.means, m.vars, m.trans_self = z["weights"], z["means"], z["vars"], z["trans_self"]
        return m

    def scorer(self) -> "GMMScorer":
        return GMMScorer(self)


class GMMScorer:
    """Быстрая оценка log p(x|состояние) для всех состояний (предвычисленные матрицы, float32)."""

    def __init__(self, model: AcousticModel):
        S, M, D = model.means.shape
        self.n_pstates = S
        self.n_mix = M
        inv = 1.0 / model.vars
        const = np.log(np.maximum(model.weights, 1e-10)) - 0.5 * (
            D * LOG2PI + np.log(model.vars).sum(-1) + (model.means ** 2 * inv).sum(-1))
        self._A = (-0.5 * inv).reshape(S * M, D).T.astype(np.float32)
        self._B = (model.means * inv).reshape(S * M, D).T.astype(np.float32)
        self._c = const.reshape(-1).astype(np.float32)

    def log_likelihoods(self, feats: np.ndarray) -> np.ndarray:
        X = np.asarray(feats, dtype=np.float32)
        ll = (X * X) @ self._A + X @ self._B + self._c
        return logsumexp(ll.reshape(X.shape[0], self.n_pstates, self.n_mix), axis=2)
