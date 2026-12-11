"""Prepare a deterministic speaker-disjoint Russian LibriSpeech pilot from pinned Parquet files."""
import hashlib
import heapq
import io
import json
import random
import re
import wave
from pathlib import Path

import pyarrow.parquet as pq
import requests

ROOT = Path("data/ruls-pilot")
REVISION = "a519c986bb3342cc8136d3d14e5ad8a4f1e1a2bd"
BASE = f"https://huggingface.co/datasets/istupakov/russian_librispeech/resolve/{REVISION}/data"
SPLITS = {
    "train": ([f"train-{n:05}-of-00024" for n in (0, 6, 12, 18, 23)], 1000),
    "validation": (["validation-00000-of-00001"], 500),
    "test": (["test-00000-of-00001"], 500),
}


def get_file(name):
    cache = ROOT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (name + ".parquet")
    if not path.exists():
        with requests.get(f"{BASE}/{path.name}?download=true", stream=True, timeout=120) as response:
            response.raise_for_status()
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as output:
                for block in response.iter_content(1024 * 1024):
                    output.write(block)
            pq.ParquetFile(tmp)
            tmp.replace(path)
    return pq.ParquetFile(path)


def main():
    rng = random.Random(20261212)
    used_speakers, used_audio, used_text = set(), set(), set()
    for split, (shards, limit) in SPLITS.items():
        (ROOT / split).mkdir(parents=True, exist_ok=True)
        records = []
        for shard in shards:
            table = get_file(shard)
            texts = table.read(columns=["text"]).column(0).to_pylist()
            candidates = list(range(len(texts)))
            rng.shuffle(candidates)
            indices = set()
            for i in candidates:
                text = texts[i]
                if text not in used_text and re.fullmatch("[а-яё -]+", text):
                    indices.add(i)
                    used_text.add(text)
                if len(indices) == limit:
                    break
            start = 0
            for batch in table.iter_batches(batch_size=16, columns=["audio","audio_filepath"]):
                for i, row in enumerate(batch.to_pylist(), start):
                    if i not in indices:
                        continue
                    blob = row["audio"]["bytes"]
                    with wave.open(io.BytesIO(blob)) as wav:
                        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000,1,2)
                        pcm = wav.readframes(wav.getnframes())
                        assert len(pcm) == 2 * wav.getnframes()
                    sha = hashlib.sha256(pcm).hexdigest()
                    if sha in used_audio:
                        continue
                    used_audio.add(sha)
                    source = row["audio_filepath"]
                    speaker = source.split("/")[1]
                    assert speaker not in used_speakers
                    name = f"{split}/{shard}-{i}.wav"
                    (ROOT / name).write_bytes(blob)
                    records.append(dict(path=name,speaker=speaker,source=source,seconds=len(pcm)/32000,
                                        sha256=sha,text=texts[i]))
                start += batch.num_rows
            print(shard,len(records),flush=True)
        (ROOT / f"{split}.json").write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf8")
        with (ROOT / f"{split}.tsv").open("w",encoding="utf8") as manifest:
            for r in records:
                print(r["path"],r["text"],sep="\t",file=manifest)
        speakers = {r["speaker"] for r in records}
        used_speakers.update(speakers)
        print(split,len(records),len(speakers),sum(r["seconds"] for r in records),flush=True)

    # Include common Russian words irrespective of the held-out transcripts.
    with Path("models/voxforge-ru/voxforge_ru.arpa").open(encoding="utf8") as arpa:
        for line in arpa:
            if line.strip() == "\\1-grams:":
                break
        def unigrams():
            for line in arpa:
                if not line.strip():
                    break
                score, word, *_ = line.split()
                if re.fullmatch("[а-яё]+", word):
                    yield float(score), word
        words = heapq.nlargest(2000, unigrams())
    assert len(words) == 2000
    (ROOT / "lm-vocabulary.txt").write_text("\n".join(w for _, w in words)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
