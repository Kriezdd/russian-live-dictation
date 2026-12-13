"""Сменные движки распознавания с общим потоковым интерфейсом.

Любой движок обязан иметь:
    sample_rate: int                 — ожидаемая частота входа (16000)
    reset()                          — начать новую фразу
    accept_waveform(samples)         — float32 [-1,1] или int16
    partial() -> str                 — промежуточный текст
    finalize() -> RecognitionResult  — итог (text, words, audio_sec, proc_sec, rtf)

Движки:
    asr — наша GMM-HMM (StreamingRecognizer), нужна обученная модель (--model папка)
    vosk  — готовый локальный движок Vosk (Kaldi). Нужны `pip install vosk` и модель:
            либо папка со скачанной моделью (--model путь, https://alphacephei.com/vosk/models),
            либо без --model: Vosk сам скачает малую русскую модель (--vosk-lang ru, нужен интернет).
Vosk нужен только для проверки конвейера (микрофон, фразы, метрики) и как ориентир по качеству.
"""
from __future__ import annotations

import json
import time
from typing import List, Optional, Tuple

import numpy as np

from .audio import to_float32
from .model import RecognitionResult


class VoskEngine:
    def __init__(self, model_path: Optional[str] = None, lang: str = "ru", sample_rate: int = 16000):
        try:
            import vosk
        except ImportError as e:
            raise RuntimeError("Не установлен vosk: pip install vosk") from e
        try:
            vosk.SetLogLevel(-1)
        except Exception:
            pass
        self._vosk = vosk
        self.sample_rate = sample_rate
        self.model = vosk.Model(model_path) if model_path else vosk.Model(lang=lang)
        self.reset()

    def _new_recognizer(self):
        rec = self._vosk.KaldiRecognizer(self.model, self.sample_rate)
        try:
            rec.SetWords(True)
        except Exception:
            pass
        return rec

    def reset(self) -> None:
        self._rec = self._new_recognizer()
        self._texts: List[str] = []
        self._words: List[Tuple[str, float]] = []
        self._audio = 0.0
        self._proc = 0.0

    def _take(self, res_json: str) -> None:
        r = json.loads(res_json)
        if r.get("text"):
            self._texts.append(r["text"])
            for w in r.get("result", []):
                self._words.append((w["word"], float(w.get("end", 0.0))))

    def accept_waveform(self, samples: np.ndarray) -> None:
        x = np.clip(to_float32(samples), -1.0, 1.0)
        pcm = (x * 32767.0).astype("<i2").tobytes()
        t0 = time.perf_counter()
        if self._rec.AcceptWaveform(pcm):         # Vosk сам нашёл конец фразы внутри блока
            self._take(self._rec.Result())
        self._proc += time.perf_counter() - t0
        self._audio += len(x) / self.sample_rate

    def partial(self) -> str:
        p = json.loads(self._rec.PartialResult()).get("partial", "")
        return " ".join(self._texts + ([p] if p else [])).strip()

    def finalize(self) -> RecognitionResult:
        t0 = time.perf_counter()
        self._take(self._rec.FinalResult())
        self._proc += time.perf_counter() - t0
        return RecognitionResult(" ".join(self._texts).strip(), list(self._words), self._audio, self._proc)


def create_engine(name: str, model_path: Optional[str] = None, decoder_overrides: Optional[dict] = None,
                  vosk_lang: str = "ru", lm_bin: Optional[str] = None, context_offsets=None,
                  lm_orders=None):
    """Фабрика движков. decoder_overrides — только для asr (beam, lm_scale, ...)."""
    if lm_orders and (name != "asr" or not lm_bin):
        raise ValueError("--lm-orders требует --engine asr и --lm-bin")
    if name == "vosk":
        if context_offsets:
            raise ValueError("--context-offsets requires asr")
        if lm_bin:
            raise ValueError("--lm-bin поддерживается только движком asr")
        return VoskEngine(model_path, vosk_lang)
    if name == "asr":
        if not model_path:
            raise RuntimeError("Для движка asr укажите --model <папка обученной модели>")
        from .config import DecoderConfig, from_dict, to_dict
        from .model import ASRModel
        model = ASRModel.load(model_path, lm_bin=lm_bin, context_offsets=context_offsets)
        if lm_orders:
            from .lm import OrderMix
            model.lm = OrderMix.load(model.lm, lm_bin, lm_orders)
        cfg = from_dict(DecoderConfig, to_dict(model.decoder_cfg))
        for k, v in (decoder_overrides or {}).items():
            if v is not None:
                setattr(cfg, k, v)
        return model.recognizer(cfg)
    raise ValueError(f"Неизвестный движок: {name}")


def recognize_with_engine(engine, wave: np.ndarray, chunk_ms: float = 100.0) -> RecognitionResult:
    """Подать запись в движок блоками, как поток, и получить итог."""
    engine.reset()
    n = max(1, int(engine.sample_rate * chunk_ms / 1000.0))
    for i in range(0, len(wave), n):
        engine.accept_waveform(wave[i:i + n])
    return engine.finalize()
