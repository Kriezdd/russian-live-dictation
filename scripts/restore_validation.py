"""Recover only the published RuLS validation WAVs from the pinned shard."""
import hashlib
import io
import wave

from scripts.generalization import ROOT, read


def main():
    import pyarrow.parquet as pq
    shard = "validation-00000-of-00001"
    manifest = {r["path"]: r for r in read(ROOT/"validation.json")}
    f = pq.ParquetFile(ROOT/"cache"/(shard+".parquet"))
    (ROOT/"validation").mkdir(exist_ok=True)
    i = 0
    for batch in f.iter_batches(batch_size=32, columns=["audio"]):
        for row in batch.to_pylist():
            path = f"validation/{shard}-{i}.wav"
            i += 1
            if path not in manifest:
                continue
            r = manifest.pop(path)
            data = row["audio"]["bytes"]
            with wave.open(io.BytesIO(data)) as w:
                assert (w.getframerate(),w.getnchannels(),w.getsampwidth()) == (16000,1,2)
                assert hashlib.sha256(w.readframes(w.getnframes())).hexdigest() == r["sha256"]
            target = ROOT/path
            if target.exists():
                if target.read_bytes() != data:
                    raise ValueError(f"Different existing WAV: {path}")
            else:
                target.write_bytes(data)
    if manifest:
        raise ValueError("Incomplete validation shard")


if __name__ == "__main__":
    main()
