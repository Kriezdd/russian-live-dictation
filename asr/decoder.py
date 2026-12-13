"""Потоковый декодер: Viterbi по префиксному дереву словаря + N-граммная ЯМ (лучевой поиск).

Устройство:
  * Словарь -> префиксное дерево фонем; каждый узел = фонема = 3 состояния HMM. Все состояния
    дерева хранятся в плоских numpy-массивах, и один кадр обрабатывается векторными операциями
    (без Python-циклов по состояниям). Между словами — необязательная пауза `sil`.
  * ЯМ применяется на границе слова. Каждое состояние хранит указатель на запись последнего
    слова (backpointer); из записей восстанавливается история (2 слова для триграмм).
  * На границе слова можно сохранить несколько контекстов с разницей оценок.
    Они разделяют акустический путь следующего слова до его завершения.
  * Потоковость: `advance()` принимает любое число кадров; `partial()` в любой момент
    возвращает текущую лучшую гипотезу; `finalize()` завершает высказывание.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import DecoderConfig
from .g2p import Lexicon, within_word_contexts
from .lm import BOS, EOS, NGramLM

NEG = np.float32(-1e30)
_HALF_NEG = -5e29


@dataclass
class Hypothesis:
    words: List[str] = field(default_factory=list)
    end_frames: List[int] = field(default_factory=list)   # кадр окончания каждого слова
    score: float = float("-inf")

    @property
    def text(self) -> str:
        return " ".join(self.words)


class LexiconTree:
    """Префиксное дерево словаря в виде плоских массивов (строится один раз и делится между декодерами)."""

    def __init__(self, lexicon: Lexicon, phone_to_id: Dict[str, int], sil_id: int, trans_self: np.ndarray, first_state=None):
        trie: Dict[Tuple[int, int], int] = {}
        node_phone: List[int] = []
        emissions = []
        node_parent: List[int] = []
        ends: Dict[int, List[str]] = {}
        skipped = 0
        for word, variants in lexicon.prons.items():
            for pron in variants:
                if not pron or any(p not in phone_to_id for p in pron):
                    skipped += 1
                    continue
                parent = -1
                for left, ph, right in within_word_contexts(pron):
                    state = phone_to_id[ph] * 3 if first_state is None else first_state(
                        left, ph, right)
                    key = (parent, state)
                    node = trie.get(key)
                    if node is None:
                        node = len(node_phone)
                        trie[key] = node
                        node_phone.append(phone_to_id[ph])
                        emissions.append(state)
                        node_parent.append(parent)
                    parent = node
                ends.setdefault(parent, [])
                if word not in ends[parent]:
                    ends[parent].append(word)
        self.skipped_prons = skipped
        N = len(node_phone)
        self.n_nodes = N
        # узел N — пауза (sil)
        phones = np.array(node_phone + [sil_id], np.int64)
        S = (N + 1) * 3
        self.n_states = S
        transition_states = (phones[:, None] * 3 + np.arange(3)[None, :]).reshape(-1)
        ts = np.clip(trans_self[transition_states], 1e-4, 1 - 1e-4)
        self.state_pid = (np.array(emissions + [sil_id * 3])[:, None] + np.arange(3)).ravel()
        self.lp_self = np.log(ts).astype(np.float32)
        self.lp_fwd = np.log(1.0 - ts).astype(np.float32)
        self.first_idx = np.arange(N + 1) * 3
        self.last_idx = self.first_idx + 2
        k = np.arange(S) % 3
        self.inner_idx = np.flatnonzero(k > 0)
        self.prev_inner = self.inner_idx - 1
        # откуда берётся вход в первое состояние узла: ex[parent] | корневой вход (N+1) | вход паузы (N+2)
        src = np.array(node_parent + [N + 2], np.int64)
        src = np.where(src == -1, N + 1, src)
        self.ent_src = src
        self.we_nodes = np.array(sorted(ends), np.int64)
        self.we_words = [ends[n] for n in self.we_nodes]
        self.sil_node = N


class StreamingDecoder:
    def __init__(self, tree: LexiconTree, lm: NGramLM, cfg: DecoderConfig):
        self.tree, self.lm, self.cfg = tree, lm, cfg
        self._lm_cache: Dict[tuple, float] = {}
        self.reset()

    # ------------------------------------------------------------------ состояние
    def reset(self) -> None:
        S = self.tree.n_states
        self.d = np.full(S, NEG, np.float32)
        self.bp = np.full(S, -1, np.int32)
        self.t = 0
        self._offset = 0.0
        self.rec_word: List[str] = []
        self.rec_prev: List[int] = []
        self.rec_frame: List[int] = []
        self.alternatives = {}
        if len(self._lm_cache) > 2_000_000:
            self._lm_cache.clear()

    def _hist(self, b: int) -> Tuple[str, str]:
        if b < 0:
            return BOS, BOS
        p = self.rec_prev[b]
        return (self.rec_word[p] if p >= 0 else BOS), self.rec_word[b]

    def _lp(self, w2: str, w1: str, w: str) -> float:
        key = (w2, w1, w)
        v = self._lm_cache.get(key)
        if v is None:
            v = self.lm.logprob(w, (w2, w1))
            self._lm_cache[key] = v
        return v

    def _new_record(self, word: str, prev: int, frame: int) -> int:
        self.rec_word.append(word)
        self.rec_prev.append(prev)
        self.rec_frame.append(frame)
        return len(self.rec_word) - 1

    def _chain(self, b: int) -> Tuple[List[str], List[int]]:
        words, frames = [], []
        while b >= 0:
            words.append(self.rec_word[b])
            frames.append(self.rec_frame[b])
            b = self.rec_prev[b]
        return words[::-1], frames[::-1]

    # ------------------------------------------------------------------ лучший конец слова
    def _best_word_end(self, ex: np.ndarray, exbp: np.ndarray, final: bool = False):
        tr, cfg = self.tree, self.cfg
        if len(tr.we_nodes) == 0:
            return None
        sc = ex[tr.we_nodes]
        ok = np.flatnonzero(sc > _HALF_NEG)
        if ok.size == 0:
            return None
        if ok.size > cfg.max_word_ends:
            ok = ok[np.argpartition(-sc[ok], cfg.max_word_ends)[:cfg.max_word_ends]]
        if cfg.histories > 1:
            candidates = {}
            for i in ok:
                leader = int(exbp[tr.we_nodes[i]])
                for b, delta in self.alternatives.get(leader, ((leader, 0.0),)):
                    w2, w1 = self._hist(b)
                    for w in tr.we_words[i]:
                        score = float(sc[i]) + delta + cfg.lm_scale * self._lp(w2, w1, w) + cfg.word_penalty
                        if final:
                            score += cfg.lm_scale * self._lp(w1, w, EOS)
                        key = (w1, w)
                        if key not in candidates or score > candidates[key][0]:
                            candidates[key] = (score, w, b)
            ranked = sorted(candidates.values(), key=lambda c: -c[0])
            if not final:
                self._runners = ranked[1:cfg.histories]
            return ranked[0]
        best = None
        for i in ok:
            b = int(exbp[tr.we_nodes[i]])
            w2, w1 = self._hist(b)
            base = float(sc[i])
            for w in tr.we_words[i]:
                tot = base + cfg.lm_scale * self._lp(w2, w1, w) + cfg.word_penalty
                if final:
                    tot += cfg.lm_scale * self._lp(w1, w, EOS)
                if best is None or tot > best[0]:
                    best = (tot, w, b)
        return best

    # ------------------------------------------------------------------ один кадр
    def _step(self, row: np.ndarray) -> None:
        tr, cfg = self.tree, self.cfg
        d, bp, N = self.d, self.bp, tr.n_nodes
        ex = d[tr.last_idx] + tr.lp_fwd[tr.last_idx]          # выход из узла (N+1,)
        exbp = bp[tr.last_idx]
        lp_sil, lp_nosil = np.log(cfg.sil_prob), np.log(1.0 - cfg.sil_prob)

        if self.t == 0:
            we_score, we_bp = 0.0, -1
            sil_ex, sil_bp = float(NEG), -1
        else:
            sil_ex, sil_bp = float(ex[N]), int(exbp[N])
            best = self._best_word_end(ex, exbp)
            if best is None:
                we_score, we_bp = float(NEG), -1
            else:
                tot, w, b = best
                we_score, we_bp = tot, self._new_record(w, b, self.t)
                if cfg.histories > 1:
                    histories = [(we_bp, 0.0)]
                    for score, word, prev in self._runners:
                        if score >= tot - cfg.beam:
                            histories.append((self._new_record(word, prev, self.t), score - tot))
                    self.alternatives[we_bp] = histories

        root_entry, root_bp = float(NEG), -1
        sil_entry = float(NEG)
        if we_score > _HALF_NEG:
            root_entry, root_bp = we_score + lp_nosil, we_bp
            sil_entry = we_score + lp_sil
        if sil_ex > max(root_entry, _HALF_NEG):
            root_entry, root_bp = sil_ex, sil_bp

        ex_ext = np.empty(N + 3, np.float32)
        bp_ext = np.empty(N + 3, np.int32)
        ex_ext[:N + 1], bp_ext[:N + 1] = ex, exbp
        ex_ext[N + 1], bp_ext[N + 1] = root_entry, root_bp
        ex_ext[N + 2], bp_ext[N + 2] = sil_entry, we_bp
        entry, ebp = ex_ext[tr.ent_src], bp_ext[tr.ent_src]

        new = d + tr.lp_self                                   # петля
        nbp = bp.copy()
        mv = d[tr.prev_inner] + tr.lp_fwd[tr.prev_inner]       # переход внутри узла
        cur = new[tr.inner_idx]
        sel = mv > cur
        new[tr.inner_idx] = np.where(sel, mv, cur)
        nbp[tr.inner_idx] = np.where(sel, bp[tr.prev_inner], nbp[tr.inner_idx])
        cur = new[tr.first_idx]                                # вход в узел
        sel = entry > cur
        new[tr.first_idx] = np.where(sel, entry, cur)
        nbp[tr.first_idx] = np.where(sel, ebp, nbp[tr.first_idx])

        new += row[tr.state_pid]
        best_s = new.max()
        self._offset += float(best_s)
        new -= best_s
        new[new < -cfg.beam] = NEG
        self.d, self.bp = new, nbp
        self.t += 1

    # ------------------------------------------------------------------ публичный API
    def advance(self, scores: np.ndarray) -> None:
        """scores: (n, n_pstates) лог-правдоподобия кадров."""
        for row in np.asarray(scores, dtype=np.float32):
            self._step(row)

    def partial(self) -> Hypothesis:
        if self.t == 0:
            return Hypothesis()
        j = int(np.argmax(self.d))
        words, frames = self._chain(int(self.bp[j]))
        return Hypothesis(words, frames, self._offset + float(self.d[j]))

    def finalize(self) -> Hypothesis:
        """Завершить высказывание: лучшая гипотеза, закончившаяся словом или паузой (+ вероятность </s>)."""
        tr, cfg = self.tree, self.cfg
        if self.t == 0:
            return Hypothesis()
        ex = self.d[tr.last_idx] + tr.lp_fwd[tr.last_idx]
        exbp = self.bp[tr.last_idx]
        cands: List[Tuple[float, List[str], List[int]]] = []
        best = self._best_word_end(ex, exbp, final=True)
        if best is not None:
            tot, w, b = best
            words, frames = self._chain(b)
            cands.append((tot, words + [w], frames + [self.t]))
        s0 = tr.sil_node * 3
        # EOS depends on history. Compare all reachable silence states
        # after applying EOS, even if the leading acoustic path differs.
        for k in range(3):
            v = float(self.d[s0 + k])
            if v <= _HALF_NEG:
                continue
            b = int(self.bp[s0 + k])
            for prev, delta in self.alternatives.get(b, ((b, 0.0),)):
                w2, w1 = self._hist(prev)
                words, frames = self._chain(prev)
                cands.append((v + delta + cfg.lm_scale * self._lp(w2, w1, EOS), words, frames))
        if not cands:                      # запасной вариант: лучшая текущая гипотеза
            return self.partial()
        tot, words, frames = max(cands, key=lambda c: c[0])
        return Hypothesis(words, frames, self._offset + tot)
