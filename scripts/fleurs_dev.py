"""Russian FLEURS dev only. CC BY 4.0, google/fleurs, see docs/project-plan.md."""
import hashlib
import io
import random
import tarfile
import numpy as np
from scipy.io.wavfile import read as read_wav

from asr.g2p import normalize_text, tokens_pronounceable
from scripts.generalization import ROOT, read

DATA = ROOT.parent/"local-audit/fleurs"


def inputs():
    excluded = {tuple(normalize_text(r["text"])) for r in read(ROOT/"20h/train.json")}
    excluded_pcm = {r["sha256"] for r in read(ROOT/"20h/train.json")}
    rows = [line.split("\t") for line in (DATA/"dev.tsv").read_text("utf8").splitlines()]
    random.Random(20261213).shuffle(rows)
    chosen, ids = {}, set()
    for n in range(7, 14):
        count = 0
        for uid, filename, _, transcript, _, samples, _ in rows:
            words = tuple(transcript.split())
            if (len(words) != n or not tokens_pronounceable(words)
                    or uid in ids or words in excluded):
                continue
            chosen["dev/"+filename] = (" ".join(words), int(samples))
            ids.add(uid)
            excluded.add(words)
            count += 1
            if count == 2:
                break
        if count != 2:
            raise ValueError(n)
    decoded = {}
    with tarfile.open(DATA/"dev.tar.gz", "r|gz") as archive:
        for entry in archive:
            if entry.name not in chosen or not entry.isfile():
                continue
            ref, samples = chosen[entry.name]
            sr, x = read_wav(io.BytesIO(archive.extractfile(entry).read()))
            if sr != 16000 or x.shape != (samples,) or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError((entry.name, sr, x.shape, samples))
            pcm = np.clip(np.rint(x*32768), -32768, 32767).astype("<i2")
            key = hashlib.sha256(pcm.tobytes()).hexdigest()
            if key in excluded_pcm:
                raise ValueError("Repeated PCM")
            excluded_pcm.add(key)
            decoded[entry.name] = ("unknown", ref, x)
    for name in chosen:
        yield decoded[name]
