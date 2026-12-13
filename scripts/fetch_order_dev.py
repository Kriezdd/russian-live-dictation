"""Download pinned development resources only. Verify before publishing each local file."""
import argparse
import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen

from scripts.generalization import ROOT

RULS = "https://huggingface.co/datasets/istupakov/russian_librispeech/resolve/a519c986bb3342cc8136d3d14e5ad8a4f1e1a2bd/data/"
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ru_ru/"
DATA = ROOT.parent/"local-audit/fleurs"


def obtain(url, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        sha = hashlib.sha256()
        with target.open("rb") as stream:
            for block in iter(lambda: stream.read(1048576), b""):
                sha.update(block)
        if sha.hexdigest() != expected:
            raise ValueError(f"Unexpected local data at {target}, refusing overwrite")
        return
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        path = Path(temp)/"download"
        sha = hashlib.sha256()
        with urlopen(url, timeout=180) as stream, path.open("wb") as out:
            for block in iter(lambda: stream.read(1048576), b""):
                sha.update(block)
                out.write(block)
        if sha.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {target}")
        path.rename(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="+", choices=["C","E"])
    tags = parser.parse_args().tags
    if "C" in tags:
        from scripts.restore_validation import main as restore
        name = "validation-00000-of-00001.parquet"
        obtain(RULS+name, ROOT/"cache"/name,
               "6b5ec45bbd0957e20944446bfccea67222f4d352366fda9d68c0c796f2573a2c")
        restore()
    if "E" in tags:
        obtain(FLEURS+"dev.tsv", DATA/"dev.tsv",
               "25d9dc88a7533fc0f303354a8e6d3c8186c557229c9a0024487090a11226171e")
        obtain(FLEURS+"audio/dev.tar.gz", DATA/"dev.tar.gz",
               "4dc533cd0f312f749bd6d0fe968f3183288d938e07ed97dc141d9f10570457f9")


if __name__ == "__main__":
    main()
