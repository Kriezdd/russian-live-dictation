"""Обучение монофонной GMM-HMM на CPU.

Схема (аналог HTK/Kaldi «flat start» + Viterbi-обучение):
  0. Признаки (39-мерные) считаются один раз и кэшируются на диск (.npy).
  1. Плоский старт: все состояния = глобальное среднее/дисперсия; первая сегментация — равномерная.
  2. Цикл: выравнивание Viterbi (с необязательными паузами между словами) -> накопление статистик
     (по кадрам, закреплённым за состоянием, с мягким распределением по компонентам смеси)
     -> переоценка средних, дисперсий, весов и переходных вероятностей.
  3. После нескольких итераций число гауссиан удваивается (1 -> 2 -> 4 -> ...), снова итерации.
Статистики суммируются между процессами, поэтому обучение масштабируется на ядра (--jobs).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .acoustic import AcousticModel, STATES_PER_PHONE, comp_loglik, logsumexp
from .align import build_graph, uniform_path, viterbi
from .audio import load_audio
from .config import FeatureConfig, TrainConfig, from_dict, to_dict
from .features import FeatureExtractor


# ============================================================================ статистики
class Stats:
    def __init__(self, S: int, M: int, D: int):
        self.occ = np.zeros((S, M))
        self.sx = np.zeros((S, M, D))
        self.sxx = np.zeros((S, M, D))
        self.n_self = np.zeros(S)
        self.n_fwd = np.zeros(S)
        self.score = 0.0
        self.frames = 0
        self.utts = 0
        self.failed = 0

    def add(self, o: "Stats") -> None:
        for name in ("occ", "sx", "sxx", "n_self", "n_fwd"):
            getattr(self, name).__iadd__(getattr(o, name))
        self.score += o.score
        self.frames += o.frames
        self.utts += o.utts
        self.failed += o.failed


def _process_utt(X: np.ndarray, words: List[List[int]], m: dict, cfg: TrainConfig, st: Stats, uniform: bool) -> None:
    T = len(X)
    g = build_graph(words, m["sil_id"], m["trans_self"], cfg.sil_prob)
    if T < g.n_min_frames:
        st.failed += 1
        return
    uniq, inv = np.unique(g.pid, return_inverse=True)
    comp = comp_loglik(X, m["weights"][uniq], m["means"][uniq], m["vars"][uniq])     # (T, U, M)
    if uniform:
        path, score = uniform_path(g, T), 0.0
    else:
        emit = logsumexp(comp, axis=2)[:, inv]
        path, score = viterbi(g, emit)
        if path is None:
            st.failed += 1
            return
    u_path = inv[path]
    cl = comp[np.arange(T), u_path, :]                                               # (T, M)
    gam = np.exp(cl - logsumexp(cl, axis=1)[:, None])
    for u in np.unique(u_path):
        sel = u_path == u
        gs, xs, p = gam[sel], X[sel], uniq[u]
        st.occ[p] += gs.sum(0)
        st.sx[p] += gs.T @ xs
        st.sxx[p] += gs.T @ (xs * xs)
    gpid = g.pid[path]
    same = path[1:] == path[:-1]
    np.add.at(st.n_self, gpid[:-1][same], 1)
    np.add.at(st.n_fwd, gpid[:-1][~same], 1)
    st.score += score
    st.frames += T
    st.utts += 1


def _worker(args) -> Stats:
    items, m, cfg_d, uniform = args
    cfg = from_dict(TrainConfig, cfg_d)
    S, M, D = m["means"].shape
    st = Stats(S, M, D)
    for feat_path, words in items:
        _process_utt(np.load(feat_path).astype(np.float64), words, m, cfg, st, uniform)
    return st


# ============================================================================ переоценка
def update_model(model: AcousticModel, st: Stats, cfg: TrainConfig, gvar: np.ndarray) -> None:
    occ = st.occ
    tot = occ.sum(1)
    ok = occ > cfg.min_comp_occ                                           # (S, M)
    occ_safe = np.maximum(occ, 1e-10)[..., None]
    mean = np.where(ok[..., None], st.sx / occ_safe, model.means)
    var = st.sxx / occ_safe - mean ** 2
    var = np.maximum(var, cfg.var_floor_ratio * gvar)
    var = np.where(ok[..., None], var, model.vars)
    w = np.where(ok, occ, np.maximum(occ, 1e-2))
    w = w / w.sum(1, keepdims=True)
    has = (tot >= 1.0)[:, None]                                           # состояния без данных не трогаем
    model.means = np.where(has[..., None], mean, model.means)
    model.vars = np.where(has[..., None], var, model.vars)
    model.weights = np.where(has, w, model.weights)
    n = st.n_self + st.n_fwd
    ts = (st.n_self + 0.5) / (n + 1.0)
    model.trans_self = np.where(n >= 1, np.clip(ts, 0.05, 0.95), model.trans_self)


# ============================================================================ признаки
def _extract_one(args):
    audio_path, out_path, feat_cfg_d, prior = args
    cfg = from_dict(FeatureConfig, feat_cfg_d)
    fe = FeatureExtractor(cfg, prior)
    wav = load_audio(audio_path, cfg.sample_rate)
    feats = fe.extract(wav)
    np.save(out_path, feats.astype(np.float32))
    return len(feats)


def estimate_cmn_prior(audio_paths: List[str], feat_cfg: FeatureConfig, n: int, seed: int) -> np.ndarray:
    """Среднее статических MFCC по части корпуса — «априорное» среднее для начала потока."""
    rnd = random.Random(seed)
    sample = audio_paths if len(audio_paths) <= n else rnd.sample(audio_paths, n)
    fe = FeatureExtractor(feat_cfg)
    acc, cnt = np.zeros(feat_cfg.n_ceps), 0
    for p in sample:
        s = fe.static_frames(load_audio(p, feat_cfg.sample_rate))
        if len(s):
            acc += s.sum(0)
            cnt += len(s)
    return acc / max(cnt, 1)


# ============================================================================ основной цикл
def train_acoustic(items: List[Tuple[str, List[List[str]]]], phones: List[str], feat_cfg: FeatureConfig,
                   cfg: TrainConfig, work_dir: str, out_path: str,
                   log: Callable[[str], None] = print, reuse_feats: bool = False,
                   initial: Optional[AcousticModel] = None,
                   on_iteration: Optional[Callable[[AcousticModel, int], None]] = None) -> AcousticModel:
    """items: [(путь_к_аудио, [[фонемы слова1], [фонемы слова2], ...]), ...]"""
    os.makedirs(work_dir, exist_ok=True)
    feat_dir = os.path.join(work_dir, "feats")
    os.makedirs(feat_dir, exist_ok=True)
    p2i = {p: i for i, p in enumerate(phones)}

    # ---- 1. признаки
    t0 = time.time()
    prior_file = os.path.join(work_dir, "cmn_prior.npy")
    signature = hashlib.sha256(json.dumps([to_dict(feat_cfg), cfg.seed, cfg.prior_utts],
                                          sort_keys=True).encode())
    for audio, _ in items:
        path = Path(audio).resolve()
        stat = path.stat()
        signature.update(json.dumps([str(path), stat.st_size, stat.st_mtime_ns]).encode())
    marker = Path(work_dir) / "features.sha256"
    reuse_feats = (reuse_feats and marker.exists() and marker.read_text() == signature.hexdigest()
                   and os.path.exists(prior_file))
    if not reuse_feats:
        marker.unlink(missing_ok=True)
    if reuse_feats:
        prior = np.load(prior_file)
    else:
        log(f"[признаки] оценка среднего (CMN prior) по ≤{cfg.prior_utts} репликам ...")
        prior = estimate_cmn_prior([a for a, _ in items], feat_cfg, cfg.prior_utts, cfg.seed)
        np.save(prior_file, prior)
    tasks = [(a, os.path.join(feat_dir, f"{i:07d}.npy"), to_dict(feat_cfg), prior) for i, (a, _) in enumerate(items)]
    if not (reuse_feats and all(os.path.exists(t[1]) for t in tasks)):
        marker.unlink(missing_ok=True)
        log(f"[признаки] извлечение 39-мерных MFCC для {len(tasks)} реплик ...")
        if cfg.n_jobs > 1:
            with ProcessPoolExecutor(cfg.n_jobs) as ex:
                lens = list(ex.map(_extract_one, tasks, chunksize=8))
        else:
            lens = [_extract_one(t) for t in tasks]
        marker.write_text(signature.hexdigest())
    else:
        lens = [len(np.load(t[1], mmap_mode="r")) for t in tasks]

    shift = feat_cfg.frame_shift_ms / 1000.0
    data = []     # (feat_path, words as phone-id lists)
    skipped = 0
    for (a, words), t, n in zip(items, tasks, lens):
        dur = n * shift
        if dur < cfg.min_utt_sec or dur > cfg.max_utt_sec:
            skipped += 1
            continue
        data.append((t[1], [[p2i[p] for p in w] for w in words]))
    total_h = sum(lens) * shift / 3600.0
    log(f"[признаки] готово за {time.time() - t0:.0f} с; реплик: {len(data)} (пропущено по длительности: {skipped}); "
        f"всего {total_h:.2f} ч аудио")
    if not data:
        raise RuntimeError("Нет подходящих реплик для обучения")

    # ---- 2. глобальные статистики, плоский старт
    D = feat_cfg.feat_dim
    s1, s2, n = np.zeros(D), np.zeros(D), 0
    for fp, _ in data:
        x = np.load(fp).astype(np.float64)
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
        n += len(x)
    gmean = s1 / n
    gvar = np.maximum(s2 / n - gmean ** 2, 1e-4)
    if initial is None:
        model = AcousticModel(phones, feat_cfg, n_mix=1, cmn_prior=prior)
        model.init_flat(gmean, gvar)
    else:
        if (initial.phones != phones or initial.feat_cfg != feat_cfg
                or not np.array_equal(initial.cmn_prior, prior)):
            raise ValueError("Несовместимые фонемы, признаки или CMN исходной модели")
        count = initial.n_mix
        for target in cfg.mixtures:
            while count < target:
                count *= 2
            if count != target:
                raise ValueError("Число компонент можно только сохранять или удваивать")
        model = initial

    def run_iteration(uniform: bool) -> Stats:
        S, M, D_ = model.means.shape
        m = dict(weights=model.weights, means=model.means, vars=model.vars,
                 trans_self=model.trans_self, sil_id=model.sil_id)
        total = Stats(S, M, D_)
        if cfg.n_jobs > 1:
            k = cfg.n_jobs * 4
            chunks = [data[i::k] for i in range(k)]
            jobs = [(c, m, to_dict(cfg), uniform) for c in chunks if c]
            with ProcessPoolExecutor(cfg.n_jobs) as ex:
                for st in ex.map(_worker, jobs):
                    total.add(st)
        else:
            total.add(_worker((data, m, to_dict(cfg), uniform)))
        return total

    # ---- 3. итерации
    if initial is None:
        log("[обучение] плоский старт, равномерная сегментация")
        st = run_iteration(uniform=True)
        update_model(model, st, cfg, gvar)
    else:
        log(f"[обучение] продолжение с {model.n_mix} компонент")
    history = []
    for stage, (n_mix, n_iter) in enumerate(zip(cfg.mixtures, cfg.iters)):
        while model.n_mix < n_mix:
            model.split_mixtures()
        for it in range(n_iter):
            t1 = time.time()
            st = run_iteration(uniform=False)
            update_model(model, st, cfg, gvar)
            avg = st.score / max(st.frames, 1)
            history.append(dict(mix=model.n_mix, iter=it + 1, avg_loglik=avg, utts=st.utts, failed=st.failed))
            log(f"[обучение] гауссиан/состояние={model.n_mix:<3d} итерация {it + 1}/{n_iter}  "
                f"ср. логправдоподобие/кадр = {avg:8.3f}  реплик={st.utts} (сбоев выравнивания: {st.failed})  "
                f"{time.time() - t1:.0f} с")
            if on_iteration is not None:
                on_iteration(model, it + 1)
        model.save(out_path)
        if stage < len(cfg.mixtures) - 1:
            model.save(os.path.join(work_dir, f"acoustic-{model.n_mix}.npz"))
    return model
