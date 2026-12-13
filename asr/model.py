"""Контейнер модели (папка на диске) и потоковый распознаватель.

Структура папки модели:
    config.json      — параметры признаков и декодера
    acoustic.npz     — GMM-HMM
    lexicon.txt      — произносительный словарь (слово <TAB> фонемы)
    lm.json.gz       — N-граммная языковая модель
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .acoustic import AcousticModel, AcousticScorer
from .audio import to_float32
from .config import DecoderConfig, FeatureConfig, from_dict, load_json, save_json, to_dict
from .decoder import Hypothesis, LexiconTree, StreamingDecoder
from .features import FeatureExtractor
from .g2p import Lexicon
from .lm import NGramLM, OrderMix, PocketSphinxLM


@dataclass
class RecognitionResult:
    text: str
    words: List[Tuple[str, float]] = field(default_factory=list)   # (слово, время конца в секундах)
    audio_sec: float = 0.0
    proc_sec: float = 0.0

    @property
    def rtf(self) -> float:
        """Real-Time Factor = время обработки / длительность аудио (п. 8 требований)."""
        return self.proc_sec / self.audio_sec if self.audio_sec > 0 else float("nan")


class ASRModel:
    def __init__(self, acoustic: AcousticModel, lexicon: Lexicon, lm: NGramLM,
                 decoder_cfg: Optional[DecoderConfig] = None):
        self.acoustic = acoustic
        self.lexicon = lexicon
        self.lm = lm
        self.feat_cfg: FeatureConfig = acoustic.feat_cfg
        self.decoder_cfg = decoder_cfg or DecoderConfig()
        self.context = None
        self._tree: Optional[LexiconTree] = None
        self._scorer: Optional[AcousticScorer] = None

    @property
    def tree(self) -> LexiconTree:
        if self._tree is None:
            self._tree = LexiconTree(self.lexicon, self.acoustic.phone_to_id, self.acoustic.sil_id,
                                     self.acoustic.trans_self,
                                     self.context.first_state if self.context else None)
        return self._tree

    @property
    def scorer(self) -> AcousticScorer:
        if self._scorer is None:
            self._scorer = (self.context or self.acoustic).scorer()
        return self._scorer

    def set_scorer(self, scorer: AcousticScorer) -> None:
        """Точка расширения: подмена GMM на нейросетевой акустический блок."""
        self._scorer = scorer

    # ------------------------------------------------------------------ диск
    def save(self, path: str) -> None:
        if isinstance(self.lm, (PocketSphinxLM, OrderMix)):
            raise ValueError("Внешняя языковая модель подключается для распознавания через --lm-bin")
        os.makedirs(path, exist_ok=True)
        self.acoustic.save(os.path.join(path, "acoustic.npz"))
        self.lexicon.save(os.path.join(path, "lexicon.txt"))
        self.lm.save(os.path.join(path, "lm.json.gz"))
        save_json(os.path.join(path, "config.json"),
                  {"features": to_dict(self.feat_cfg), "decoder": to_dict(self.decoder_cfg)})

    @classmethod
    def load(cls, path: str, lm_bin: Optional[str] = None, context_offsets=None) -> "ASRModel":
        cfg = load_json(os.path.join(path, "config.json"))
        am = AcousticModel.load(os.path.join(path, "acoustic.npz"))
        lex = Lexicon.load(os.path.join(path, "lexicon.txt"))
        lm = PocketSphinxLM(lm_bin) if lm_bin else NGramLM.load(os.path.join(path, "lm.json.gz"))
        model = cls(am, lex, lm, from_dict(DecoderConfig, cfg.get("decoder", {})))
        if context_offsets:
            from .context_acoustic import ContextAcoustics
            model.context = ContextAcoustics(os.path.join(path, "acoustic.npz"), context_offsets)
        return model

    def recognizer(self, decoder_cfg: Optional[DecoderConfig] = None) -> "StreamingRecognizer":
        return StreamingRecognizer(self, decoder_cfg)


class StreamingRecognizer:
    """Потоковое распознавание: accept_waveform() — по мере поступления аудио, finalize() — в конце фразы."""

    def __init__(self, model: ASRModel, decoder_cfg: Optional[DecoderConfig] = None):
        self.model = model
        self.sr = self.sample_rate = model.feat_cfg.sample_rate
        self.fe = FeatureExtractor(model.feat_cfg, model.acoustic.cmn_prior)
        self.decoder = StreamingDecoder(model.tree, model.lm, decoder_cfg or model.decoder_cfg)
        self.reset()

    def reset(self) -> None:
        self.fe.reset()
        self.decoder.reset()
        self._audio = 0.0
        self._proc = 0.0

    def _feed(self, feats: np.ndarray) -> None:
        if len(feats):
            self.decoder.advance(self.model.scorer.log_likelihoods(feats))

    def accept_waveform(self, samples: np.ndarray) -> None:
        """samples — отсчёты 16 кГц моно: float32 [-1,1] или int16."""
        x = to_float32(samples)
        t0 = time.perf_counter()
        self._feed(self.fe.accept(x))
        self._proc += time.perf_counter() - t0
        self._audio += len(x) / self.sr

    def partial(self) -> str:
        return self.decoder.partial().text

    def finalize(self) -> RecognitionResult:
        t0 = time.perf_counter()
        self._feed(self.fe.flush())
        hyp: Hypothesis = self.decoder.finalize()
        self._proc += time.perf_counter() - t0
        shift = self.model.feat_cfg.frame_shift_ms / 1000.0
        words = [(w, f * shift) for w, f in zip(hyp.words, hyp.end_frames)]
        return RecognitionResult(hyp.text, words, self._audio, self._proc)


def recognize_waveform(model: ASRModel, wave: np.ndarray, chunk_ms: float = 100.0,
                       decoder_cfg: Optional[DecoderConfig] = None) -> RecognitionResult:
    """Распознать готовую запись, подавая её блоками как поток (так работает и микрофон)."""
    rec = model.recognizer(decoder_cfg)
    n = max(1, int(model.feat_cfg.sample_rate * chunk_ms / 1000.0))
    for i in range(0, len(wave), n):
        rec.accept_waveform(wave[i:i + n])
    return rec.finalize()
