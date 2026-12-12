"""Select approximately the original training duration, balanced by reader time."""
import hashlib
import io
import json
import random
import wave
from collections import Counter, defaultdict

from asr.g2p import normalize_text, tokens_pronounceable
from scripts.prepare_ruls_pilot import ROOT, get_file

OUT = ROOT / "speaker-comparison"


def read_rows(split):
    return json.loads((ROOT / f"{split}.json").read_text(encoding="utf8"))


def main(target_seconds=None, output=OUT):
    old_train = read_rows("train")
    target = target_seconds or sum(row["seconds"] for row in old_train)
    held = read_rows("validation") + read_rows("test")
    held_speakers = {row["speaker"] for row in held}
    hashes = {row["sha256"] for row in held}
    texts = {" ".join(normalize_text(row["text"])) for row in held}
    by_reader = defaultdict(list)
    counts, durations = Counter(), Counter()
    for i in range(24):
        shard = f"train-{i:05}-of-00024"
        table = get_file(shard).read(columns=["audio_filepath", "duration", "text"])
        for index, item in enumerate(table.to_pylist()):
            source = item["audio_filepath"]
            reader = source.split("/")[1]
            counts[reader] += 1
            durations[reader] += item["duration"]
            assert reader not in held_speakers
            words = normalize_text(item["text"])
            text = " ".join(words)
            if words and tokens_pronounceable(words) and text not in texts:
                by_reader[reader].append((shard, index, source, text, item["duration"]))
    rng = random.Random(20261212)
    for candidates in by_reader.values():
        rng.shuffle(candidates)
    allocated = Counter()
    chosen = defaultdict(dict)
    total = 0
    while total < target:
        if not any(by_reader.values()):
            if target_seconds == float("inf"):
                break
            raise ValueError("Insufficient unique speech for requested duration")
        reader = min((r for r, candidates in by_reader.items() if candidates),
                     key=lambda r: (allocated[r], r))
        shard, index, source, text, seconds = by_reader[reader].pop()
        if text in texts:
            continue
        texts.add(text)
        chosen[shard][index] = (reader, source, text)
        total += seconds
        allocated[reader] += seconds

    (output / "audio").mkdir(parents=True, exist_ok=True)
    records = []
    for shard, indices in sorted(chosen.items()):
        start = 0
        for batch in get_file(shard).iter_batches(batch_size=32, columns=["audio"]):
            for i in range(start, start + batch.num_rows):
                if i not in indices:
                    continue
                blob = batch.column(0)[i-start].as_py()["bytes"]
                with wave.open(io.BytesIO(blob)) as wav:
                    assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
                    pcm = wav.readframes(wav.getnframes())
                    assert len(pcm) == 2 * wav.getnframes()
                digest = hashlib.sha256(pcm).hexdigest()
                if digest in hashes:
                    continue
                hashes.add(digest)
                reader, source, text = indices[i]
                path = f"audio/{shard}-{i}.wav"
                previous = ROOT / "50h" / path
                if target == float("inf") and previous.exists() and previous.read_bytes() == blob:
                    path = "../50h/" + path
                else:
                    (output / path).write_bytes(blob)
                records.append(dict(path=path, speaker=reader, source=source, text=text,
                                    seconds=len(pcm)/32000, sha256=digest))
            start += batch.num_rows
    rng.shuffle(records)
    seconds = sum(row["seconds"] for row in records)
    assert target == float("inf") or abs(seconds-target) < 30
    assert {row["speaker"] for row in records} == set(counts)
    for name, values in [("train", records), ("readers", {r: dict(clips=counts[r], seconds=durations[r])
                                                          for r in sorted(counts)})]:
        (output / f"{name}.json").write_text(json.dumps(values, indent=2, ensure_ascii=False), encoding="utf8")
    with (output / "train.tsv").open("w", encoding="utf8") as out:
        for r in records:
            print(r["path"], r["text"], sep="\t", file=out)
    print(sum(counts.values()), len(counts), "readers;", len(records), "selected;", seconds, "seconds")


if __name__ == "__main__":
    main()
