# asr — локальное потоковое распознавание русской речи (GMM-HMM)

[Цель, план разработки и результаты пилота на реальной речи](docs/project-plan.md).

[Как продолжить работу в новом чате](docs/handoff.md) · [Архитектура и подготовка к защите](docs/architecture.md)

## Экспериментальная версия для диктовки

Контрольная монофонная модель на 500 записях одного чтеца до поправки EOS дала CER 39,07%, WER 77,17%. Собственная GMM-HMM обучена на 20 часах речи пяти человек. В комплекте 64 компоненты на состояние, 50 000 слов и 426 дополнительных вариантов произношения. Три истории и штраф −10 заданы в конфигурации.

**Реальная диктовка.** На исходных 16 микрофонных фразах одного человека после поправки EOS монофоны дали WER 88,64%, CER 56,77%, точных фраз 0/16. Это малая диагностика. Подробности и сравнение на знакомых и новых голосах находятся в конце [протокола](docs/project-plan.md). [Как добавить записи и сравнить автоматические границы](docs/microphone-dev.md).

Для отдельного опыта с той же акустикой к команде с `--lm-bin` можно добавить `--lm-orders configs/voxforge-orders.json`. Параметр доступен в live, recognize и evaluate. Без него используется прежняя триграмма. Для сравнения подайте один WAV в обоих режимах. [Методика и результаты](docs/order-mix.md).

На [175 контрольных записях семи других дикторов](data/ruls-pilot/refinement/continued/control.json) относительно версии 32-variants CER снизился с 42,76% до 41,19%, WER с 81,40% до 79,22%. На CPU обработка готовых фраз заняла около 39% длительности аудио. Для свободной диктовки ошибок пока слишком много, возможны ошибки даже в коротких «да» и «нет».

После установки зависимостей и триграммы по инструкции ниже запустите из корня проекта

```powershell
python -m asr live --engine asr --model models/ru-gmm-20h-64-continued --lm-bin models/voxforge-ru/voxforge_ru.lm.bin
```

Для более быстрого варианта замените модель на `models/ru-gmm-20h-16` и добавьте `--histories 3`. На том же чтеце при 12 000 слов CER 49,52%, WER 85,91%, RTF 0,104.

Для шумной комнаты после установки Silero можно добавить `--silero-vad --vad-gain-db 6`.
Для коротких ответов можно дополнительно попробовать `--short-tail-ms 320`. В сегментах до 1,5 с распознаватель получит только первые 320 мс завершающей паузы. Детектор по-прежнему ждёт продолжения фразы 800 мс. Проверено на одной записи.
При шуме от касаний микрофона попробуйте также `--rumble-guard`. На одной записи он убрал последнюю ложную строку в шумовом интервале. Для проверки на своём файле добавьте `--source file --file example.wav --segment-times`.

## Базовая версия для диктовки

Комплект [ru-gmm-tuned](models/ru-gmm-tuned) использует собственную акустическую модель, обученную на 8,74 часа чтения пяти дикторов, словарь из 12 000 словоформ и внешнюю триграмму. Выбранные параметры декодера записаны в комплекте: вес триграммы 6, штраф за слово −20.

| Выборка | CER | WER | Вставки |
|---|---:|---:|---:|
| Настройка, 500 записей одного чтеца | 58,11% | 91,71% | 90 |
| Дополнительный контроль, 175 записей семи чтецов | 55,54% | 90,55% | 26 |

Для запуска из корня репозитория установите зависимости из `requirements.txt` и `pocketsphinx` в одно окружение Python. Поместите [файл внешней триграммы](https://github.com/nsu-ai-team/voxforge_ru_sphinx/blob/master/voxforge_ru.lm.bin) в `models/voxforge-ru/voxforge_ru.lm.bin`.

```powershell
python -m asr live --engine asr --model models/ru-gmm-tuned --lm-bin models/voxforge-ru/voxforge_ru.lm.bin
```

По умолчанию начало речи определяется по громкости с подтверждением в течение 160 мс. Для шумной комнаты можно попробовать локальный Silero VAD. Усиление на 6 дБ применяется только к детектору. Слова распознаёт GMM-HMM.

```powershell
python -m pip install onnxruntime
python -m pip install --no-deps silero-vad==6.3
python -m asr live --engine asr --model models/ru-gmm-tuned --lm-bin models/voxforge-ru/voxforge_ru.lm.bin --silero-vad --vad-gain-db 6
```

Для сравнения с WebRTC установите `webrtcvad-wheels` и замените оба параметра Silero на `--vad-mode 3`. На одной микрофонной записи Silero сократил число ложных строк с трёх до одной. При текущем WER расшифровки требуют существенной правки. [Следующие этапы](docs/project-plan.md#следующие-этапы) · [Результаты настройки декодера](data/ruls-pilot/speaker-comparison/decoder-tuning).

Прототип по документу требований: **реальное время**, **локально на CPU**, **GMM-HMM**,
**MFCC (13 + Δ + ΔΔ = 39)**, **N-граммная ЯМ + G2P**, **русский язык**, метрики **CER и RTF**.
Зависимости: `numpy` (обязательно), `scipy` (желательно), `sounddevice` (для микрофона).

```
pip install -r requirements.txt
# Linux, для микрофона:  sudo apt install libportaudio2
```

## Соответствие требованиям

| Раздел требований | Реализация |
|---|---|
| 1. Реальное время | `StreamingRecognizer.accept_waveform()` принимает любые блоки; `partial()` — промежуточный текст; готовые записи подаются тем же путём блоками |
| 2. Локально, CPU | чистый numpy, без GPU и внешних сервисов; обучение параллелится по ядрам (`--jobs`) |
| 3–4. GMM-HMM | `acoustic.py`, `align.py`, `train.py`: монофоны, 3 состояния, смеси диагональных гауссиан 1→2→4→…; интерфейс `AcousticScorer` позволяет позже подставить нейросеть |
| 5. MFCC 39-мерные | `features.py`, одинаковый код для обучения и потока (проверено тестом) |
| 6. N-граммная ЯМ, G2P | `lm.py` (Кнесер—Ней, триграммы), `g2p.py` (правила русского); новые слова = просто текст в корпусе ЯМ |
| 7. Русский язык | 42 фонемы + `sil`, твёрдые/мягкие согласные |
| 8. CER, RTF | `metrics.py`, команда `evaluate` |

## Быстрая проверка без данных (синтетический корпус)

Для подключения русской триграммной модели к обученной GMM-HMM установите
`pip install pocketsphinx` и передайте путь к файлу PocketSphinx:

```bash
python -m asr live --model model --lm-bin models/voxforge-ru/voxforge_ru.lm.bin
```

Та же опция работает в `recognize` и `evaluate`. Файл доступен в
[voxforge_ru_sphinx](https://github.com/nsu-ai-team/voxforge_ru_sphinx).
Внешняя модель оценивает слова из произносительного словаря выбранной акустической модели.

Для проверки на синтетическом корпусе:

```bash
python -m asr toy-data --out /tmp/toy
python -m asr train --manifest /tmp/toy/train.tsv --out /tmp/model --lm-text /tmp/toy/lm_corpus.txt \
       --mixtures 1,2,4 --iters 4,3,3
python -m asr evaluate --model /tmp/model --manifest /tmp/toy/dev.tsv
python -m unittest discover -s tests
```
На синтетике получается CER≈0% и RTF≈0.01 — это проверка конвейера, **а не качества на настоящей речи**.

## Обучение на реальных данных

1. **Аудио** → WAV, 16 кГц, моно, PCM16 (`ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`).
2. **Манифест** — TSV `путь<TAB>текст` (или JSONL `{"audio_filepath":..,"text":..}`). Для папки с парами
   `name.wav` + `name.txt`: `python -m asr prepare --audio-dir DIR --out train.tsv`.
   Транскрипты — словами (цифры/латиница пока пропускаются; нужна нормализация чисел).
   Подходящие открытые корпуса: Common Voice (ru), Golos, OpenSTT, M-AILABS — проверьте лицензии.
3. **Обучение**:
   ```bash
   python -m asr train --manifest train.tsv --out model --lm-text big_text.txt --jobs 4
   ```
   Расписание по умолчанию: гауссиан 1→2→4→8→16, итерации 6,4,4,4,6 (`--mixtures`, `--iters`).
   Признаки кэшируются в `model/work`; повторный запуск быстрее с `--reuse-feats`.
4. **Подбор ЯМ-параметров на dev**: `python -m asr tune --model model --manifest dev.tsv --save`
5. **Оценка**: `python -m asr evaluate --model model --manifest test.tsv` → CER, WER, RTF.

Свои произношения (имена, термины): файл `слово ф1 ф2 ...` → `--dict my.dict` (приоритетнее G2P).
Большой текст для ЯМ (одно предложение на строку) — главный рычаг качества; пересборка без
переобучения акустики: `python -m asr build-lm --model model --text corpus.txt`.

## Пошагово: Mozilla Common Voice (русский)

1. **Скачать** архив со страницы датасета (нужна регистрация на mozilladatacollective.com; ~6,6 ГБ, CC0; нельзя
   пытаться определять личности дикторов и перераспространять данные) и распаковать: `tar -xzf common-voice-*.tar.gz -C cv`.
2. **Установить ffmpeg** (`winget install ffmpeg` / `brew install ffmpeg` / `sudo apt install ffmpeg`).
3. **Подготовить** (MP3 → WAV 16 кГц, манифесты, текст для ЯМ без предложений из dev/test):
   ```bash
   python -m asr prepare-cv --cv-dir cv --out data --max-train 5000 --max-dev 500 --max-test 500
   ```
4. **Пробный запуск** на небольшом объёме (проверить, что всё работает, ~несколько минут):
   ```bash
   python -m asr train --manifest data/train.tsv --out model_small --lm-text data/lm_text.txt \
          --max-vocab 15000 --jobs 4 --mixtures 1,2,4 --iters 4,3,3
   python -m asr evaluate --model model_small --manifest data/dev.tsv
   ```
5. **Полный запуск** — увеличить `--max-train` (20000 ≈ 29 ч аудио), расписание по умолчанию (до 16 гауссиан),
   затем `tune --save` на dev и финальная оценка на test (`evaluate --manifest data/test.tsv`).
6. **Микрофон**: `python -m asr live --model model`.

Оценки ресурсов (один быстрый поток CPU, порядок величины): одна итерация обучения ≈ 50–100 мс на 5-секундную реплику
(16 гауссиан) → ~1 ч на итерацию при 70 ч данных на 1 ядро, делится на `--jobs`; признаки на диске ≈ 0,5 ГБ на 10 ч;
декодер: RTF ≈ 0,16 при словаре 5 тыс., ≈ 0,5 при 20 тыс., ≈ 1,2 при 50 тыс. слов — поэтому `--max-vocab`.

Особенности Common Voice: читаемые предложения (не спонтанная речь), много повторов одних и тех же предложений,
мало дикторов-женщин (≈ 15 % клипов), ЯМ по ~48 тыс. предложений — узкая; цифры и латиница в транскриптах отбрасываются.
Текст для ЯМ намеренно очищается от предложений dev/test, иначе CER на тесте будет нереально низким.

## Микрофон и другие источники

```bash
python -m asr devices                                   # список микрофонов
python -m asr live --model model                        # микрофон по умолчанию
python -m asr live --model model --device 3 --output log.txt
python -m asr live --model model --source file --file a.wav --realtime   # имитация микрофона
arecord -f S16_LE -r 16000 -c 1 | python -m asr live --model model --source stdin
```
Захват — PortAudio (`sounddevice`): 16 кГц напрямую, а если устройство не умеет — на его частоте с потоковым
ресемплингом. Границы фраз определяет энергетический детектор (`endpoint.py`, пауза `--end-silence`, 0.8 с);
пока вы говорите, показывается промежуточный текст, по паузе — итог. Программно:

```python
from asr.model import ASRModel
rec = ASRModel.load("model").recognizer()
rec.accept_waveform(chunk)      # float32 или int16, 16 кГц
print(rec.partial())
print(rec.finalize().text)
```

## Проверка без обучения: движок Vosk

Все команды `recognize`, `live`, `evaluate` принимают `--engine asr|vosk` (по умолчанию `asr`).
Vosk — готовый локальный потоковый движок, нужен, чтобы проверить микрофон, детектор фраз, метрики и получить
ориентир по качеству, пока своя модель не обучена.

```bash
pip install vosk
# модель: скачать и распаковать малую русскую модель с https://alphacephei.com/vosk/models (проверьте лицензию)
python -m asr devices
python -m asr live --engine vosk --model path/to/vosk-model-small-ru
python -m asr evaluate --engine vosk --model path/to/vosk-model-small-ru --manifest data/test.tsv
# без --model Vosk сам скачает малую русскую модель (нужен интернет): --engine vosk --vosk-lang ru
```
Тот же `evaluate` на нашем движке (`--engine asr --model model`) даёт сопоставимые CER/WER/RTF: гипотезы обоих
движков нормализуются одинаково. Адаптер (`asr/engines.py`) проверен только на имитации API Vosk — реальный
движок я запустить не мог.

## Что важно знать (ограничения v0)

* **Не проверено на реальной речи и реальном микрофоне**: в среде разработки не было ни данных, ни звукового
  устройства. Конвейер проверен на синтетике, потоковость — тестами (результат не зависит от размера блоков).
  Ожидайте, что реальное качество потребует итераций (данные, параметры, улучшения ниже).
* G2P без ударений и редукции гласных; числа и латиница не раскрываются.
* Монофонная модель — потолок качества невысокий. Дисперсии диагональные.
* Декодер плотный (векторный numpy): быстр до ~10–20 тыс. слов словаря; для больших словарей нужен список
  активных состояний. На границе слов хранится одна лучшая история (приближение).
* Детектор конца фразы — по энергии; в шуме нужен нормальный VAD.

## Дорожная карта (в порядке отдачи)

1. Трифоны с деревом решений (тайинг состояний) — главный прирост точности GMM-HMM.
2. Словарь ударений + редукция гласных в G2P; нормализация чисел.
3. LDA+MLLT/fMLLR (адаптация к диктору), Baum-Welch вместо Viterbi-обучения.
4. Декодер с lookahead ЯМ или WFST; активные списки для больших словарей.
5. Нейросетевой акустический блок (`model.set_scorer(...)`) — остальная система не меняется.

## Структура

```
asr/features.py   MFCC+Δ+ΔΔ, потоковая CMN       asr/decoder.py   потоковый лучевой декодер
asr/g2p.py        нормализация, G2P, словарь       asr/model.py     модель + StreamingRecognizer
asr/lm.py         N-граммная ЯМ (KN)               asr/sources.py   микрофон / файл / stdin
asr/acoustic.py   GMM-HMM, AcousticScorer          asr/endpoint.py  детектор фраз
asr/align.py      выравнивание Viterbi             asr/metrics.py   CER/WER/RTF
asr/train.py      обучение                         asr/cli.py       команды
```
