"""Простой энергетический детектор речи и сегментатор потока на высказывания.

Для микрофона нужно решать, когда фраза началась и закончилась. Здесь — лёгкий адаптивный порог
по энергии (оценка уровня шума по тихим участкам). Это намеренно простая замена: позже её можно
заменить нейросетевым VAD, не меняя остальной код (достаточно сохранить интерфейс `push`).
"""
from __future__ import annotations

from collections import deque
from math import ceil
from typing import Deque, List, Optional, Tuple

import numpy as np


class SileroDetector:
    """Streaming Silero inference on 512-sample frames at 16 kHz."""

    def __init__(self, gain_db=0.0):
        from importlib.metadata import distribution, PackageNotFoundError
        try:
            import onnxruntime as ort
            model = distribution("silero-vad").locate_file("silero_vad/data/silero_vad.onnx")
        except (ImportError, PackageNotFoundError) as exc:
            raise RuntimeError("Для --silero-vad нужны onnxruntime и silero-vad") from exc
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self.context = np.zeros(64, dtype=np.float32)
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.rate = np.array(16000, dtype=np.int64)
        self.gain = 10 ** (gain_db / 20)

    def is_speech(self, frame):
        frame = np.clip(frame * self.gain, -1, 1)
        samples = np.concatenate((self.context, frame))[None, :]
        probability, self.state = self.session.run(None, {"input": samples, "state": self.state, "sr": self.rate})
        self.context = frame[-64:].copy()
        return probability.item() >= 0.5


class Segmenter:
    """push(chunk) -> список событий:
         ("start", preroll_audio) — началась речь (с небольшим захватом тишины перед ней);
         ("audio", frame_audio)   — аудио внутри высказывания;
         ("end",   None)          — высказывание закончилось (после паузы `end_silence_s`).
    """

    def __init__(self, sample_rate: int = 16000, frame_ms: float = 20.0, margin_db: float = 12.0,
                 abs_min_db: float = -58.0, start_frames: int = 3, end_silence_s: float = 0.8,
                 min_speech_s: float = 0.15, preroll_s: float = 0.3, max_utt_s: float = 30.0,
                 vad_mode: Optional[int] = None, silero_vad: bool = False, vad_gain_db: float = 0.0,
                 rumble_guard: bool = False, short_tail_ms: Optional[int] = None):
        self.silero = None
        if silero_vad:
            if sample_rate != 16000 or vad_mode is not None:
                raise ValueError("Silero требует 16 кГц и используется отдельно от WebRTC")
            self.silero = SileroDetector(vad_gain_db)
            frame_ms = 32
        self.vad = None
        if vad_mode is not None:
            try:
                import webrtcvad
            except ImportError as exc:
                raise RuntimeError("Для --vad-mode установите webrtcvad-wheels") from exc
            self.vad = webrtcvad.Vad(vad_mode)
        self.sr = sample_rate
        self.fl = int(sample_rate * frame_ms / 1000.0)
        self._window = np.hanning(self.fl) if rumble_guard else None
        self._low_bins = ceil(300 * self.fl / sample_rate)
        self._rumble_bins = ceil(80 * self.fl / sample_rate)
        self.frame_s = frame_ms / 1000.0
        self.margin_db, self.abs_min_db = margin_db, abs_min_db
        self.start_frames = max(start_frames, ceil(min_speech_s / self.frame_s))
        self.end_frames = max(1, int(round(end_silence_s / self.frame_s)))
        self._keep = self.end_frames if short_tail_ms is None else max(0, ceil(short_tail_ms / frame_ms))
        self._pending = []
        self.trimmed_samples = 0
        self.max_frames = int(max_utt_s / self.frame_s)
        self._pre_frames = max(self.start_frames, 1, int(round(preroll_s / self.frame_s)))
        self._reserve = self.start_frames if rumble_guard else 0
        self._preroll: Deque[np.ndarray] = deque(maxlen=self._pre_frames + self._reserve)
        self._raw_run = 0
        self._rest = np.zeros(0, np.float32)
        self._floor: Optional[float] = None
        self._in_speech = False
        self._run = 0           # подряд идущие «речевые» кадры (в состоянии тишины)
        self._quiet = 0         # подряд идущие тихие кадры (в состоянии речи)
        self._n_frames = 0      # длина текущего высказывания

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @staticmethod
    def _db(frame: np.ndarray) -> float:
        return 10.0 * np.log10(float(np.mean(frame * frame)) + 1e-10)

    def push(self, chunk: np.ndarray) -> List[Tuple[str, Optional[np.ndarray]]]:
        events: List[Tuple[str, Optional[np.ndarray]]] = []
        x = np.concatenate([self._rest, np.asarray(chunk, np.float32)])
        n = len(x) // self.fl
        self._rest = x[n * self.fl:]
        for i in range(n):
            fr = x[i * self.fl:(i + 1) * self.fl]
            level = self._db(fr)
            if self._floor is None:
                self._floor = level
            thr = max(self._floor + self.margin_db, self.abs_min_db)
            is_speech = level > thr
            above_floor = is_speech
            if self.silero is not None:
                is_speech = self.silero.is_speech(fr)
            if self.vad is not None:
                pcm = (np.clip(fr, -1, 1) * 32767).astype("<i2").tobytes()
                is_speech = self.vad.is_speech(pcm, self.sr) and above_floor
            if not self._in_speech:
                self._raw_run = self._raw_run + 1 if is_speech else 0
                if is_speech and self._window is not None:
                    # Reject bass-dominated frames only during onset confirmation.
                    power = np.abs(np.fft.rfft(fr * self._window)) ** 2
                    total = power.sum()
                    is_speech = (power[:self._low_bins].sum() < 0.95 * total or
                                 power[:self._rumble_bins].sum() < 0.01 * total)
                # шумовой порог подстраиваем только по тихим участкам
                if not above_floor:
                    self._floor += (level - self._floor) * (0.2 if level < self._floor else 0.02)
                self._preroll.append(fr)
                self._run = self._run + 1 if is_speech else 0
                if self._run >= self.start_frames:
                    self._in_speech = True
                    self._quiet = 0
                    # Keep the original onset when the guard delays confirmation.
                    extra = min(self._reserve, self._raw_run - self.start_frames)
                    frames = list(self._preroll)[-(self._pre_frames + extra):]
                    self._raw_run = 0
                    self._n_frames = len(frames)
                    events.append(("start", np.concatenate(frames)))
                    self._preroll.clear()
            else:
                self._n_frames += 1
                if is_speech:
                    self._quiet = 0
                else:
                    self._quiet += 1
                if self._quiet > self._keep and self._n_frames * self.frame_s <= 1.5:
                    self._pending.append(fr)
                else:
                    events.extend(("audio", chunk) for chunk in self._pending)
                    self._pending.clear()
                    events.append(("audio", fr))
                if self._quiet >= self.end_frames or self._n_frames >= self.max_frames:
                    if self._quiet < self.end_frames:
                        events.extend(("audio", chunk) for chunk in self._pending)
                        self._pending.clear()
                    self.trimmed_samples = len(self._pending) * self.fl
                    self._pending.clear()
                    events.append(("end", None))
                    self._in_speech = False
                    self._run = 0
                    self._preroll.clear()
        return events

    def flush(self) -> List[Tuple[str, Optional[np.ndarray]]]:
        """Конец потока: если речь ещё идёт — закрыть высказывание."""
        rest, self._rest = self._rest, np.zeros(0, np.float32)
        if self._in_speech:
            self._in_speech = False
            self.trimmed_samples = 0
            events = [("audio", chunk) for chunk in self._pending]
            self._pending.clear()
            if rest.size:
                events.append(("audio", rest))
            return events + [("end", None)]
        return []
