"""Командная строка:  python -m asr <команда> --help

  toy-data   сгенерировать синтетический корпус для проверки конвейера
  prepare-cv подготовить Mozilla Common Voice (MP3 -> WAV, манифесты, текст ЯМ)
  prepare    собрать манифест из папки с парами  name.wav + name.txt
  train      обучить акустическую модель + ЯМ + словарь  ->  папка модели
  build-lm   пересобрать ЯМ и словарь на новом текстовом корпусе (акустика не трогается)
  recognize  распознать файл(ы)
  live       распознавание в реальном времени: микрофон / файл / stdin
  evaluate   посчитать CER, WER и RTF на манифесте
  tune       подобрать lm_scale / word_penalty на dev-наборе
  devices    список устройств ввода (микрофонов)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Iterable, List, Optional, Tuple

import numpy as np

from .audio import load_audio
from .config import DecoderConfig, FeatureConfig, TrainConfig, from_dict, load_json, save_json, to_dict
from .g2p import Lexicon, normalize_text, tokens_pronounceable
from .lm import NGramLM
from .metrics import cer, wer


# ============================================================================ вспомогательное
def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def read_manifest(path: str) -> List[Tuple[str, str]]:
    """TSV «путь<TAB>текст» или JSONL ({"audio_filepath": ..., "text": ...}). Пути — относительно манифеста."""
    base = os.path.dirname(os.path.abspath(path))
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if line.lstrip().startswith("{"):
                d = json.loads(line)
                a, t = d.get("audio_filepath") or d.get("audio") or d["path"], d["text"]
            else:
                a, _, t = line.partition("\t")
            out.append((a if os.path.isabs(a) else os.path.join(base, a), t))
    return out


def read_sentences(path: str, yo_to_ye: bool) -> Iterable[List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            toks = normalize_text(line, yo_to_ye)
            if toks and tokens_pronounceable(toks):
                yield toks


def parse_list(s: str, typ=float):
    return [typ(x) for x in s.split(",") if x.strip()]


def build_lm_and_lexicon(sentences: List[List[str]], order: int, min_count: int, user_dict: Optional[Lexicon],
                         max_vocab: int = 0):
    lm = NGramLM.train(sentences, order=order, min_count=min_count, max_vocab=max_vocab)
    lex, bad = Lexicon.build([w for w in lm.vocab() if w != "</s>"], user_dict)
    if bad:
        log(f"[словарь] не удалось получить произношение для {len(bad)} слов (пропущены)")
    return lm, lex


# ============================================================================ команды
def cmd_toy_data(a):
    from .toydata import make_toy_corpus
    tr, dv, lm = make_toy_corpus(a.out, a.n_train, a.n_dev, a.n_lm, a.seed)
    log(f"Готово:\n  train: {tr}\n  dev:   {dv}\n  текст для ЯМ: {lm}")


def cmd_prepare_cv(a):
    from .commonvoice import prepare_common_voice
    prepare_common_voice(a.cv_dir, a.out, {"train": a.max_train, "dev": a.max_dev, "test": a.max_test},
                         a.jobs, a.yo_to_ye, log=log)


def cmd_prepare(a):
    rows = []
    for root, _, files in os.walk(a.audio_dir):
        for fn in sorted(files):
            if fn.lower().endswith(".wav"):
                txt = os.path.join(root, fn[:-4] + ".txt")
                if os.path.exists(txt):
                    with open(txt, "r", encoding="utf-8") as f:
                        text = " ".join(f.read().split())
                    rows.append((os.path.relpath(os.path.join(root, fn), os.path.dirname(os.path.abspath(a.out))), text))
    with open(a.out, "w", encoding="utf-8") as f:
        for p, t in rows:
            f.write(f"{p}\t{t}\n")
    log(f"Манифест: {a.out}, реплик: {len(rows)}")


def cmd_train(a):
    from .acoustic import AcousticModel  # noqa: F401
    from .g2p import all_phones
    from .model import ASRModel
    from .train import train_acoustic

    entries = read_manifest(a.manifest)
    user_dict = Lexicon.load(a.dict) if a.dict else None
    kept, n_bad = [], 0
    for audio, text in entries:
        toks = normalize_text(text, a.yo_to_ye)
        if toks and tokens_pronounceable(toks):
            kept.append((audio, toks))
        else:
            n_bad += 1
    if n_bad:
        log(f"[данные] пропущено реплик с цифрами/латиницей/пустым текстом: {n_bad} "
            f"(числа и аббревиатуры в v0 не раскрываются — подготовьте транскрипты словами)")
    words = {w for _, t in kept for w in t}
    lex_tr, bad = Lexicon.build(words, user_dict)
    items = []
    for audio, toks in kept:
        if all(w in lex_tr for w in toks):
            items.append((audio, [list(lex_tr.prons[w][0]) for w in toks]))
    log(f"[данные] реплик для обучения: {len(items)} из {len(entries)}; слов в словаре обучения: {len(lex_tr)}")

    feat_cfg = FeatureConfig()
    tcfg = TrainConfig(n_jobs=a.jobs)
    if a.mixtures:
        tcfg.mixtures = parse_list(a.mixtures, int)
    if a.iters:
        tcfg.iters = parse_list(a.iters, int)
    if len(tcfg.iters) != len(tcfg.mixtures):
        sys.exit("--iters и --mixtures должны быть одной длины")
    os.makedirs(a.out, exist_ok=True)
    work = a.work or os.path.join(a.out, "work")
    am = train_acoustic(items, all_phones(), feat_cfg, tcfg, work, os.path.join(a.out, "acoustic.npz"),
                        log=log, reuse_feats=a.reuse_feats)

    sents = [t for _, t in kept]
    if a.lm_text:
        extra = list(read_sentences(a.lm_text, a.yo_to_ye))
        log(f"[ЯМ] дополнительный текст: {len(extra)} предложений")
        sents += extra
    lm, lex = build_lm_and_lexicon(sents, a.lm_order, a.lm_min_count, user_dict, a.max_vocab)
    ASRModel(am, lex, lm, DecoderConfig()).save(a.out)
    log(f"[готово] модель сохранена в {a.out}  (слов в словаре: {len(lex)}, порядок ЯМ: {a.lm_order})")
    if not a.lm_text:
        log("Совет: ЯМ построена только по транскриптам обучающей выборки. "
            "Для нормального качества передайте большой текстовый корпус: --lm-text corpus.txt")


def cmd_build_lm(a):
    from .model import ASRModel
    m = ASRModel.load(a.model)
    user_dict = Lexicon.load(a.dict) if a.dict else None
    sents = list(read_sentences(a.text, a.yo_to_ye))
    log(f"[ЯМ] предложений: {len(sents)}")
    lm, lex = build_lm_and_lexicon(sents, a.order, a.min_count, user_dict, a.max_vocab)
    ASRModel(m.acoustic, lex, lm, m.decoder_cfg).save(a.model)
    log(f"[готово] обновлены lm.json.gz и lexicon.txt; слов: {len(lex)}")


def _decoder_cfg(model, a) -> DecoderConfig:
    cfg = from_dict(DecoderConfig, to_dict(model.decoder_cfg))
    for name in ("beam", "lm_scale", "word_penalty", "sil_prob"):
        v = getattr(a, name, None)
        if v is not None:
            setattr(cfg, name, v)
    return cfg


def _engine(a):
    from .engines import create_engine
    over = {k: getattr(a, k, None) for k in ("beam", "lm_scale", "word_penalty", "sil_prob", "histories")}
    return create_engine(a.engine, a.model, over, a.vosk_lang, a.lm_bin, a.context_offsets,
                         lm_orders=a.lm_orders)


def _add_engine_args(p):
    p.add_argument("--lm-orders", help="JSON с весами 1/2/3-грамм для --lm-bin (эксперимент)")
    p.add_argument("--context-offsets", help="NPZ с адаптацией внутрисловных трифонов")
    p.add_argument("--lm-bin", help="внешняя языковая модель PocketSphinx для движка asr")
    p.add_argument("--engine", choices=["asr", "vosk"], default="asr", help="движок распознавания")
    p.add_argument("--vosk-lang", default="ru", help="для vosk без --model: язык модели для автоскачивания")


def cmd_recognize(a):
    rec = _engine(a)
    sr = rec.sample_rate
    n = int(sr * a.chunk_ms / 1000)
    for path in a.files:
        wav = load_audio(path, sr)
        rec.reset()
        last = ""
        for i in range(0, len(wav), n):
            rec.accept_waveform(wav[i:i + n])
            if a.partials:
                p = rec.partial()
                if p != last:
                    print(f"  … {p}", file=sys.stderr)
                    last = p
        res = rec.finalize()
        print(f"{path}\t{res.text}" + (f"\tRTF={res.rtf:.3f}" if a.rtf else ""))


def cmd_devices(a):
    from .sources import list_input_devices
    for line in list_input_devices():
        print(line)


def cmd_live(a):
    from .endpoint import Segmenter
    from .sources import FileSource, MicrophoneSource, StdinSource

    rec = _engine(a)
    sr = rec.sample_rate
    if a.source == "mic":
        src = MicrophoneSource(a.device, sr, a.block_ms)
        log(f"Микрофон: {src.device_name} (захват {src.capture_sr} Гц). Говорите. Ctrl+C — выход.")
    elif a.source == "file":
        if not a.file:
            sys.exit("--source file требует --file путь.wav")
        src = FileSource(a.file, sr, a.block_ms, realtime=a.realtime)
    else:
        src = StdinSource(sr, a.block_ms)

    seg = Segmenter(sr, end_silence_s=a.end_silence, max_utt_s=a.max_utt,
                    vad_mode=a.vad_mode, silero_vad=a.silero_vad, vad_gain_db=a.vad_gain_db,
                    rumble_guard=a.rumble_guard, short_tail_ms=a.short_tail_ms)
    out_f = open(a.output, "a", encoding="utf-8") if a.output else None
    tty = sys.stdout.isatty()
    tot_audio = tot_proc = 0.0
    state = {"in": False, "last": ""}
    samples = 0
    segment_samples = 0

    def finish():
        nonlocal tot_audio, tot_proc
        res = rec.finalize()
        tot_audio += res.audio_sec
        tot_proc += res.proc_sec
        if tty:
            sys.stdout.write("\r" + " " * 100 + "\r")
        if res.text:
            stamp = time.strftime('%H:%M:%S')
            if a.segment_times:
                end = samples // seg.fl * seg.fl - seg.trimmed_samples
                stamp = f"{(end - segment_samples) / sr:.3f}-{end / sr:.3f}"
            line = f"[{stamp}] {res.text}"
            print(line + (f"   (RTF {res.rtf:.2f})" if a.rtf else ""), flush=True)
            if out_f:
                out_f.write(res.text + "\n")
                out_f.flush()
        rec.reset()
        state.update({"in": False, "last": ""})

    def handle(events):
        nonlocal segment_samples
        for ev, audio in events:
            if ev == "start":
                segment_samples = len(audio)
                rec.reset()
                state["in"] = True
                rec.accept_waveform(audio)
            elif ev == "audio" and state["in"]:
                segment_samples += len(audio)
                rec.accept_waveform(audio)
            elif ev == "end" and state["in"]:
                finish()

    try:
        for chunk in src:
            # At most one completed frame per push when tracking exact segment boundaries.
            if a.segment_times:
                for i in range(0, len(chunk), seg.fl):
                    part = chunk[i:i + seg.fl]
                    samples += len(part)
                    handle(seg.push(part))
            else:
                handle(seg.push(chunk))
            if state["in"] and tty and a.partials:
                p = rec.partial()
                if p != state["last"]:
                    sys.stdout.write("\r" + ("… " + p)[:99].ljust(100))
                    sys.stdout.flush()
                    state["last"] = p
        handle(seg.flush())
    except KeyboardInterrupt:
        handle(seg.flush())
    finally:
        src.close()
        if out_f:
            out_f.close()
    if tot_audio > 0:
        log(f"Итого: аудио {tot_audio:.1f} с, обработка {tot_proc:.1f} с, RTF = {tot_proc / tot_audio:.3f}")
    if a.source == "mic" and (src.dropped_blocks or src.overflows):
        log(f"Внимание: потеряно блоков {src.dropped_blocks}, переполнений входа {src.overflows} — система не успевает (RTF≈1?)")


def cmd_evaluate(a):
    from .engines import recognize_with_engine
    engine = _engine(a)
    entries = read_manifest(a.manifest)
    if a.limit:
        entries = entries[:a.limit]
    refs, hyps = [], []
    tot_a = tot_p = 0.0
    out = open(a.out, "w", encoding="utf-8") if a.out else None
    for i, (audio, text) in enumerate(entries):
        ref = " ".join(normalize_text(text, a.yo_to_ye))
        res = recognize_with_engine(engine, load_audio(audio, engine.sample_rate), a.chunk_ms)
        hyp = " ".join(normalize_text(res.text, a.yo_to_ye))      # одинаковая нормализация для любого движка
        refs.append(ref)
        hyps.append(hyp)
        tot_a += res.audio_sec
        tot_p += res.proc_sec
        if out:
            out.write(f"{audio}\t{ref}\t{hyp}\n")
        if a.show and i < a.show:
            print(f"REF: {ref}\nHYP: {hyp}\n")
    if out:
        out.close()
    print(f"Реплик: {len(refs)}   аудио: {tot_a:.1f} с")
    print(f"CER = {100 * cer(refs, hyps):.2f}%    WER = {100 * wer(refs, hyps):.2f}%    "
          f"RTF = {tot_p / max(tot_a, 1e-9):.3f}  ({'быстрее' if tot_p < tot_a else 'МЕДЛЕННЕЕ'} реального времени)")


def cmd_tune(a):
    from .decoder import StreamingDecoder
    from .features import FeatureExtractor
    from .model import ASRModel
    model = ASRModel.load(a.model)
    entries = read_manifest(a.manifest)[:a.limit] if a.limit else read_manifest(a.manifest)
    fe = FeatureExtractor(model.feat_cfg, model.acoustic.cmn_prior)
    refs, emis = [], []
    log(f"Предвычисление акустических оценок для {len(entries)} реплик ...")
    for audio, text in entries:
        feats = fe.extract(load_audio(audio, model.feat_cfg.sample_rate))
        emis.append(model.scorer.log_likelihoods(feats))
        refs.append(" ".join(normalize_text(text, a.yo_to_ye)))
    best = None
    base = from_dict(DecoderConfig, to_dict(model.decoder_cfg))
    if a.beam is not None:
        base.beam = a.beam
    if a.sil_prob is not None:
        base.sil_prob = a.sil_prob
    for ls in parse_list(a.lm_scale):
        for wp in parse_list(a.word_penalty):
            cfg = from_dict(DecoderConfig, to_dict(base))
            cfg.lm_scale, cfg.word_penalty = ls, wp
            dec = StreamingDecoder(model.tree, model.lm, cfg)
            hyps = []
            for e in emis:
                dec.reset()
                dec.advance(e)
                hyps.append(dec.finalize().text)
            c, w = cer(refs, hyps), wer(refs, hyps)
            print(f"lm_scale={ls:<6g} word_penalty={wp:<6g}  CER={100 * c:6.2f}%  WER={100 * w:6.2f}%", flush=True)
            if best is None or c < best[0]:
                best = (c, ls, wp)
    print(f"\nЛучшее: lm_scale={best[1]:g}, word_penalty={best[2]:g}  (CER {100 * best[0]:.2f}%)")
    if a.save:
        model.decoder_cfg.lm_scale, model.decoder_cfg.word_penalty = best[1], best[2]
        cfgp = os.path.join(a.model, "config.json")
        d = load_json(cfgp)
        d["decoder"] = to_dict(model.decoder_cfg)
        save_json(cfgp, d)
        log(f"Сохранено в {cfgp}")


# ============================================================================ разбор аргументов
def _add_decoder_args(p):
    p.add_argument("--histories", type=int, choices=range(1, 9), help="число историй на границе слова")
    p.add_argument("--beam", type=float)
    p.add_argument("--lm-scale", dest="lm_scale", type=float)
    p.add_argument("--word-penalty", dest="word_penalty", type=float)
    p.add_argument("--sil-prob", dest="sil_prob", type=float)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="asr", description="Локальное потоковое распознавание русской речи (GMM-HMM)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("toy-data", help="синтетический корпус для проверки конвейера")
    p.add_argument("--out", required=True)
    p.add_argument("--n-train", type=int, default=200)
    p.add_argument("--n-dev", type=int, default=30)
    p.add_argument("--n-lm", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_toy_data)

    p = sub.add_parser("prepare", help="манифест из папки с name.wav + name.txt")
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("prepare-cv", help="Common Voice: MP3 -> WAV 16 кГц, манифесты, текст для ЯМ")
    p.add_argument("--cv-dir", required=True, help="папка с распакованным архивом")
    p.add_argument("--out", required=True)
    p.add_argument("--max-train", type=int, default=20000, help="сколько реплик train взять (0 = не брать)")
    p.add_argument("--max-dev", type=int, default=1000)
    p.add_argument("--max-test", type=int, default=1000)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--yo-to-ye", action="store_true")
    p.set_defaults(fn=cmd_prepare_cv)

    p = sub.add_parser("train", help="обучить модель")
    p.add_argument("--manifest", required=True, help="TSV «путь<TAB>текст» или JSONL")
    p.add_argument("--out", required=True, help="папка модели")
    p.add_argument("--dict", help="пользовательский словарь произношений: «слово ф1 ф2 ...»")
    p.add_argument("--lm-text", help="большой текстовый корпус для ЯМ (одно предложение в строке)")
    p.add_argument("--lm-order", type=int, default=3)
    p.add_argument("--lm-min-count", type=int, default=1)
    p.add_argument("--max-vocab", type=int, default=0, help="оставить N самых частых слов (рекомендуется ≤20000)")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--mixtures", help="расписание числа гауссиан, напр. 1,2,4,8,16")
    p.add_argument("--iters", help="итерации на этап, напр. 6,4,4,4,6")
    p.add_argument("--work", help="папка для кэша признаков (по умолчанию <out>/work)")
    p.add_argument("--reuse-feats", action="store_true", help="не пересчитывать признаки")
    p.add_argument("--yo-to-ye", action="store_true", help="заменять ё на е в текстах")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("build-lm", help="пересобрать ЯМ и словарь")
    p.add_argument("--model", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--dict")
    p.add_argument("--order", type=int, default=3)
    p.add_argument("--min-count", type=int, default=1)
    p.add_argument("--max-vocab", type=int, default=0)
    p.add_argument("--yo-to-ye", action="store_true")
    p.set_defaults(fn=cmd_build_lm)

    p = sub.add_parser("recognize", help="распознать файл(ы)")
    p.add_argument("--model", help="папка модели asr, либо папка модели Vosk")
    _add_engine_args(p)
    p.add_argument("files", nargs="+")
    p.add_argument("--chunk-ms", type=float, default=100.0)
    p.add_argument("--partials", action="store_true", help="печатать промежуточные гипотезы в stderr")
    p.add_argument("--rtf", action="store_true")
    _add_decoder_args(p)
    p.set_defaults(fn=cmd_recognize)

    p = sub.add_parser("live", help="распознавание в реальном времени")
    p.add_argument("--model", help="папка модели asr, либо папка модели Vosk")
    _add_engine_args(p)
    p.add_argument("--source", choices=["mic", "file", "stdin"], default="mic")
    p.add_argument("--device", help="индекс или часть названия устройства (см. команду devices)")
    p.add_argument("--file", help="для --source file")
    p.add_argument("--segment-times", action="store_true",
                   help="показать границы обработанных сегментов в секундах от начала потока")
    p.add_argument("--realtime", action="store_true", help="для файла: подавать с темпом реального времени")
    p.add_argument("--block-ms", type=float, default=100.0)
    p.add_argument("--end-silence", type=float, default=0.8, help="пауза (с), завершающая фразу")
    p.add_argument("--short-tail-ms", type=int, choices=range(0, 1501), metavar="MS",
                   help="оставить MS мс конечной паузы в сегментах до 1,5 с (эксперимент)")
    detector = p.add_mutually_exclusive_group()
    detector.add_argument("--vad-mode", type=int, choices=range(4), help="WebRTC VAD: 0–3, 3 — самый строгий")
    detector.add_argument("--silero-vad", action="store_true", help="локальный детектор речи Silero (CPU)")
    p.add_argument("--vad-gain-db", type=float, default=0, help="усиление только входа Silero VAD, дБ")
    p.add_argument("--rumble-guard", action="store_true",
                   help="экспериментальная защита от низкочастотного шума при старте речи")
    p.add_argument("--max-utt", type=float, default=30.0, help="макс. длина фразы (с)")
    p.add_argument("--no-partials", dest="partials", action="store_false", help="не показывать промежуточный текст")
    p.add_argument("--rtf", action="store_true")
    p.add_argument("--output", help="дописывать распознанные фразы в файл")
    _add_decoder_args(p)
    p.set_defaults(fn=cmd_live, partials=True)

    p = sub.add_parser("evaluate", help="CER / WER / RTF на манифесте")
    p.add_argument("--model", help="папка модели asr, либо папка модели Vosk")
    _add_engine_args(p)
    p.add_argument("--manifest", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--show", type=int, default=5, help="сколько примеров REF/HYP напечатать")
    p.add_argument("--out", help="сохранить TSV: путь, эталон, гипотеза")
    p.add_argument("--chunk-ms", type=float, default=100.0)
    p.add_argument("--yo-to-ye", action="store_true")
    _add_decoder_args(p)
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("tune", help="подбор lm_scale / word_penalty")
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--lm-scale", dest="lm_scale", default="4,7,10,14,20")
    p.add_argument("--word-penalty", dest="word_penalty", default="-20,-10,0,10,20")
    p.add_argument("--beam", type=float)
    p.add_argument("--sil-prob", dest="sil_prob", type=float)
    p.add_argument("--limit", type=int)
    p.add_argument("--save", action="store_true", help="записать лучшие параметры в config.json модели")
    p.add_argument("--yo-to-ye", action="store_true")
    p.set_defaults(fn=cmd_tune)

    p = sub.add_parser("devices", help="список микрофонов")
    p.set_defaults(fn=cmd_devices)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
